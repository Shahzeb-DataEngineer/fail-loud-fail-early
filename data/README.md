# Datasets

Raw data (~1.7 GB total) is downloaded once with the commands below into this
directory. Layout expected by `code/common.py` (paths relative to `data/`):

```
data/
  yellow_2024-01.parquet   # reference month (NYC Taxi)
  yellow_2024-02.parquet   # fault substrate + clean
  yellow_2024-03.parquet   # clean
  yellow_2024-04.parquet   # clean
  citibike_202401/         # reference month (Citi Bike), extracted CSVs
  citibike_202402/         # fault substrate + clean, extracted CSVs
  online_retail.zip        # raw UCI workbook download (see below)
  online_retail_raw/Online Retail.xlsx  # extracted raw workbook
  retail_201105.parquet    # reference month (Online Retail, May 2011)
  retail_201106.parquet    # fault substrate + clean (June 2011)
  retail_201107.parquet    # clean (July 2011)
```

## Download

```bash
cd data
# NYC Yellow Taxi (NYC Taxi & Limousine Commission, public data)
for m in 01 02 03 04; do
  curl -o yellow_2024-$m.parquet \
    https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-$m.parquet
done
# Citi Bike (Lyft / NYC Bike Share, public data). Note: the key format is
# YYYYMM-citibike-tripdata.zip (no ".csv" in the name).
for m in 202401 202402; do
  curl -o citibike_$m.zip https://s3.amazonaws.com/tripdata/$m-citibike-tripdata.zip
  unzip -o -q citibike_$m.zip -d citibike_$m
done
# Online Retail (UCI ML Repository, dataset 352, CC BY 4.0). Monthly
# partitions are built from the raw workbook with build_retail.py:
curl -o online_retail.zip "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
unzip -o -q online_retail.zip -d online_retail_raw
python ../code/build_retail.py   # -> retail_201105/06/07.parquet
```

## Provenance & licenses

- NYC TLC trip record data: public data published by the NYC Taxi &
  Limousine Commission (https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- Citi Bike trip history: public data published by Citi Bike / Lyft
  (https://citibikenyc.com/system-data).
- Online Retail: UK online-retail transactions, UCI Machine Learning
  Repository dataset 352 (https://archive.ics.uci.edu/dataset/352/online+retail),
  CC BY 4.0, donated by Dr Daqing Chen. Full provenance, partition choice,
  and column mapping: ../results/retail_provenance.md.

All three datasets are used as time-partitioned batch feeds. January 2024
is the reference batch for NYC Taxi and Citi Bike; May 2011 is the
reference batch for Online Retail.
