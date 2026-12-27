import xarray as xr

file_path = r"data.nc"

ds = xr.open_dataset(file_path)

print(ds)
print("\nVariables:")
print(list(ds.data_vars))

print("\nFirst 5 records:")
print(ds.to_dataframe().head())