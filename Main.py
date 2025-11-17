import numpy as np

#setting random seed for reproducibility
rng = np.random.default_rng(42)

# Task 1: Load data and show shape + sample
data = np.genfromtxt('forestfires_historical.csv', delimiter=',', skip_header=1, dtype=float)
header = np.genfromtxt('forestfires_historical.csv', delimiter=',', max_rows=1, dtype=str)

print("Headers:", header)
print("Shape:", data.shape)
print("First 3 rows:\n", data[:3])

# Task 2: Compute basic stats for area
area = data[:, 12]
amin = np.min(area)
amax = np.max(area)
amean = np.mean(area)
count_zero = np.sum(area == 0)
count_positive = np.sum(area > 0)

print("\nTask 2:")
print(f"Min area: {amin}")
print(f"Mean area: {amean}")
print(f"Max area: {amax}")
print(f"Count area == 0: {count_zero}")
print(f"Count area > 0: {count_positive}")

# Task 3: Boolean mask for hot & dry days
temp = data[:, 8]
rain = data[:, 11]
ISI = data[:, 7]
mask = (rain == 0) & (temp > 25.0)
mean_ISI = np.mean(ISI[mask])

print("\nTask 3:")
print(f"Hot & dry rows: {np.sum(mask)}")
print(f"Mean ISI on hot & dry days: {mean_ISI}")

# Task 4: Compute FMI derived feature
FFMC = data[:, 3]
DMC = data[:, 4]
DC = data[:, 5]
FMI = 0.3*FFMC + 0.4*DMC + 0.3*DC

print("\nTask 4:")
print(f"FMI min: {np.min(FMI)}")
print(f"FMI max: {np.max(FMI)}")
print(f"FMI mean: {np.mean(FMI)}")

# Task 5: Find month with highest median area
months = data[:, 2]
unique_months = np.unique(months)
medians = []

for m in unique_months:
    month_data = area[months == m]
    medians.append(np.median(month_data))
    print(f"Month {int(m)} median area: {np.median(month_data)}")

best_month_index = np.argmax(medians)
best_month = int(unique_months[best_month_index])
best_median = medians[best_month_index]

print("\nTask 5:")
print(f"Highest median month: {best_month} with median area = {best_median}")

# Task 6: Normalize temp and compute RH z-scores
temp_min = np.min(temp)
temp_max = np.max(temp)
temp_norm = (temp - temp_min) / (temp_max - temp_min)

RH = data[:, 9]
RH_mean = np.mean(RH)
RH_std = np.std(RH)
RH_z = (RH - RH_mean) / RH_std

print("\nTask 6:")
print("temp_norm min:", np.min(temp_norm))
print("temp_norm max:", np.max(temp_norm))
print("RH z-mean:", np.mean(RH_z))
print("RH z-std:", np.std(RH_z))

# Task 7: Correlation between temp and area
corr = round(np.corrcoef(temp, area)[0, 1], 3)

print("\nTask 7:")
print(f"Correlation (temp vs area): {corr}")

# Task 8: Find top 5 largest area entries
top5_idx = np.argsort(area)[-5:][::-1]
top5_areas = area[top5_idx]

print("\nTask 8:")
print("Top 5 areas:", top5_areas)
print("Top 5 indices:", top5_idx)
