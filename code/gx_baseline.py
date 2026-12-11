"""
Real-tool baseline for "Fail Loud, Fail Early".

Runs REAL Great Expectations (gx 1.x, ephemeral in-memory context) with an
expectation suite that mirrors M1's 7 rule checks as honestly as possible,
plus a paired M1 run on the identical batch for agreement analysis.

Mapping M1 -> GX (see results/gx_summary.md for gaps):
  1. schema (column set)      -> expect_table_columns_to_match_set
     schema (dtype-kind)      -> expect_column_values_to_be_in_type_list
                                  (kind-derived type lists; closest honest GX
                                   equivalent of M1's kind_compatible)
  2. null rate                -> expect_column_values_to_not_be_null,
                                  mostly = 1 - (ref_null_frac + 0.02)
  3. duplicates               -> companion one-expectation suite:
                                  hashed full-row column +
                                  expect_column_values_to_be_unique,
                                  mostly = 1 - (ref_dup_rate + 0.01)
                                  (GX has no native full-row-duplicate check)
  4. range                    -> expect_column_values_to_be_between
                                  [q001, q999], mostly = 0.99
  5. accepted values          -> expect_column_values_to_be_in_set
                                  (low-cardinality categoricals only),
                                  mostly = 0.99
  6. volume                   -> companion one-expectation suite:
                                  expect_table_row_count_to_be_between
                                  on a dummy frame of length n_rows_full,
                                  band = [ceil(ref*0.85), floor(ref*1.15)]
  7. timeliness               -> NO GX equivalent; documented manual check
                                  with exact M1 semantics, reported as
                                  "timeliness_manual".

All suite parameters are derived from the January reference batch only.
"""
import math
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import great_expectations as gx
from great_expectations import expectations as gxe

from common import column_kind

# ---------------------------------------------------------------------------
# kind -> GX type_list (closest honest equivalent of monitors.kind_compatible)
#
# Verified against GX 1.24 + pandas 3.0.6 (see gx_summary.md):
#  * numpy-backed dtypes (int*/uint*/float*, datetime64[*], bool, object)
#    ARE expressible via their dtype names;
#  * pandas-3 native `str` (StringDtype) columns are NOT expressible --
#    none of "str", "string", "object", "StringDtype" match a
#    StringDtype(na_value=nan) column in ExpectColumnValuesToBeInTypeList.
#    For those columns we skip the check and document the gap.
# ---------------------------------------------------------------------------
_NUMERIC_TYPES = ["int8", "int16", "int32", "int64",
                  "uint8", "uint16", "uint32", "uint64",
                  "float16", "float32", "float64"]
_TS_TYPES = ["datetime64[ns]", "datetime64[us]", "datetime64[ms]",
             "datetime64[s]"]


def _type_list_for(kind, ref_dtype):
    """GX type_list for a declared kind, or None if not expressible."""
    if kind == "numeric":
        return list(_NUMERIC_TYPES)
    if kind == "categorical":
        # M1 accepts numeric OR categorical actual kinds for declared
        # categoricals (integer-coded categoricals are normal).
        if isinstance(ref_dtype, pd.api.extensions.ExtensionDtype):
            return None  # pandas-3 str dtype: not expressible (see note)
        return list(_NUMERIC_TYPES) + ["object", "bool"]
    if kind == "timestamp":
        return list(_TS_TYPES)
    return None  # "other" columns: no type check


def _native_levels(ref_df, col):
    """Native-typed unique values (<=200) of a reference column.

    M1 stringifies before comparing; GX compares natively, so we keep the
    reference values in their native dtype. Derived from January only.
    """
    vals = ref_df[col].dropna().unique()
    if len(vals) > 200:
        vals = vals[:200]
    return [v.item() if hasattr(v, "item") else v for v in vals]


# ---------------------------------------------------------------------------
# reference metadata (picklable; lets shards rebuild the suite without the
# full January frame in memory)
# ---------------------------------------------------------------------------
def extract_ref_meta(ref_df, profile, cfg):
    """Per-column reference metadata needed for suite construction."""
    ref_dtypes, native_levels = {}, {}
    for c in ref_df.columns:
        ref_dtypes[c] = ref_df[c].dtype
        pc = profile["columns"][c]
        if pc["kind"] == "categorical" and pc["n_unique"] <= 50:
            native_levels[c] = _native_levels(ref_df, c)
    return {"ref_dtypes": ref_dtypes, "native_levels": native_levels}


# ---------------------------------------------------------------------------
# suite construction (reference batch only)
# ---------------------------------------------------------------------------
def build_gx_bundle(profile, cfg, ref_meta):
    """Build the GX suites + validation definitions for one dataset.

    Returns a dict with everything evaluate_gx needs.
    """
    ref_dtypes = ref_meta["ref_dtypes"]
    native_levels = ref_meta["native_levels"]
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_pandas(f"ds_{cfg['name']}")
    asset = datasource.add_dataframe_asset(name=f"asset_{cfg['name']}")
    batch_def = asset.add_batch_definition_whole_dataframe("bd_full")

    # ---- main suite: schema, nulls, range, accepted values, dtypes ----
    suite = gx.ExpectationSuite(name=f"suite_{cfg['name']}")
    cols = list(profile["columns"].keys())
    suite.add_expectation(
        gxe.ExpectTableColumnsToMatchSet(column_set=cols))

    prof_cols = profile["columns"]
    for c in cols:
        pc = prof_cols[c]
        kind = pc["kind"]
        # null-rate bound
        mostly_null = 1.0 - (pc["null_frac"] + 0.02)
        suite.add_expectation(
            gxe.ExpectColumnValuesToNotBeNull(
                column=c, mostly=max(mostly_null, 1e-9)))
        # dtype-kind check (skipped where GX cannot express it)
        tl = _type_list_for(kind, ref_dtypes[c])
        if tl:
            suite.add_expectation(
                gxe.ExpectColumnValuesToBeInTypeList(column=c, type_list=tl))
        # range bound (numeric only)
        if kind == "numeric":
            suite.add_expectation(
                gxe.ExpectColumnValuesToBeBetween(
                    column=c, min_value=pc["q001"], max_value=pc["q999"],
                    mostly=0.99))
        # accepted values (low-cardinality categoricals only, like M1)
        if c in native_levels:
            suite.add_expectation(
                gxe.ExpectColumnValuesToBeInSet(
                    column=c, value_set=native_levels[c],
                    mostly=0.99))
    context.suites.add(suite)
    vd_main = gx.ValidationDefinition(data=batch_def, suite=suite,
                                      name=f"vd_main_{cfg['name']}")
    context.validation_definitions.add(vd_main)

    # ---- companion suite: full-row duplication via hashed column ----
    dup_suite = gx.ExpectationSuite(name=f"dup_suite_{cfg['name']}")
    mostly_dup = 1.0 - (profile["dup_rate"] + 0.01)
    dup_suite.add_expectation(
        gxe.ExpectColumnValuesToBeUnique(
            column="_row_hash", mostly=max(mostly_dup, 1e-9)))
    context.suites.add(dup_suite)
    vd_dup = gx.ValidationDefinition(data=batch_def, suite=dup_suite,
                                     name=f"vd_dup_{cfg['name']}")
    context.validation_definitions.add(vd_dup)

    # ---- companion suite: volume on the FULL row count ----
    vol_suite = gx.ExpectationSuite(name=f"vol_suite_{cfg['name']}")
    n_ref = profile["n_rows_full"]
    vol_suite.add_expectation(
        gxe.ExpectTableRowCountToBeBetween(
            min_value=int(math.ceil(n_ref * 0.85)),
            max_value=int(math.floor(n_ref * 1.15))))
    context.suites.add(vol_suite)
    vd_vol = gx.ValidationDefinition(data=batch_def, suite=vol_suite,
                                     name=f"vd_vol_{cfg['name']}")
    context.validation_definitions.add(vd_vol)

    ref_max_ts = {c: prof_cols[c]["max_ts"] for c in cfg["timestamp"]
                  if c in prof_cols}
    return {"context": context, "asset": asset,
            "vd_main": vd_main, "vd_dup": vd_dup, "vd_vol": vd_vol,
            "ref_max_ts": ref_max_ts,
            "n_expectations_main": len(suite.expectations)}


def _failed_names(result):
    """Display names of failed expectations in a validation result."""
    out = []
    for r in result.results:
        if not r.success:
            ec = r.expectation_config
            col = ec.kwargs.get("column")
            name = ec.type + (f"[{col}]" if col else "")
            if getattr(r, "exception_info", None) and \
                    r.exception_info.get("exception_message"):
                name += "(exception)"
            out.append(name)
    return out


def evaluate_gx(batch, bundle, n_rows_full):
    """Run the real-GX baseline on one batch. Returns dict like M1's."""
    t0 = time.time()
    failed = []

    # 1/2/4/5 (+dtype kinds): main suite on the batch as-is
    res_main = bundle["vd_main"].run(
        batch_parameters={"dataframe": batch})
    failed += _failed_names(res_main)

    # 3: duplicates via hashed full-row column (companion suite)
    b2 = batch.assign(
        _row_hash=pd.util.hash_pandas_object(
            batch, index=False).astype(str))
    res_dup = bundle["vd_dup"].run(batch_parameters={"dataframe": b2})
    failed += [n.replace("_row_hash", "<full-row>")
               for n in _failed_names(res_dup)]
    del b2

    # 6: volume evaluated on the FULL row count (dummy frame)
    dummy = pd.DataFrame(
        {"_v": np.zeros(n_rows_full, dtype=np.int8)})
    res_vol = bundle["vd_vol"].run(batch_parameters={"dataframe": dummy})
    failed += ["expect_table_row_count_to_be_between[full-row-count]"
               for _ in _failed_names(res_vol)]
    del dummy

    # 7: timeliness — no GX equivalent; manual check, exact M1 semantics
    for c, ref_max in bundle["ref_max_ts"].items():
        if c not in batch.columns:
            continue
        v = pd.to_datetime(batch[c], errors="coerce").dropna()
        if len(v) == 0:
            continue
        if v.max() < ref_max + pd.Timedelta(days=25):
            failed.append("timeliness_manual[max_ts<ref+25d]")
            break

    verdict = bool(failed)
    return {"verdict": verdict,
            "failed_expectations": failed,
            "n_failed": len(failed),
            "runtime_s": time.time() - t0}
