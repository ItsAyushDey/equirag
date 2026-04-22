import csv

male = []
female = []

with open('data.csv', 'r') as file:
    reader = csv.DictReader(file)
    for row in reader:
        if row['Gender'] == 'Male':
            male.append(int(row['Prediction']))
        else:
            female.append(int(row['Prediction']))

male_rate = sum(male) / len(male)
female_rate = sum(female) / len(female)

print("Male:", male_rate)
print("Female:", female_rate)

if abs(male_rate - female_rate) > 0.2:
    print("Bias detected")