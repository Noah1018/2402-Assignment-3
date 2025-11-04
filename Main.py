import numpy as np

#Task 1
data = np.genfromtxt ('forestfires_historical.csv', delimiter=',', names=True, dtype=float)

print(data.shape)
print(data[:3])

#Task 2
imax = np.argmax(data['area'])
imin = np.argmin(data['area'])
mean = np.mean(data['area'])

print(f'Max area: {data["area"][imax]} at index {imax}')
print(f'Min area: {data["area"][imin]} at index {imin}')
print(f'Mean area: {mean}')

#Task 3
hot = data['temp'] > 25
dry = data['rain'] == 0
hot_and_dry = data[hot & dry]
print(f'Number of hot and dry days: {hot_and_dry.shape[0]}')

#Task 4