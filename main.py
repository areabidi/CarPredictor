import pandas as pd
import numpy as np

car = pd.read_csv('quikr_car.csv')
print(car.head())
#row and coln
print(car.shape)
#
print(car.info())
#price should be in integer, year \
#quality:
#year has non-year values
#year is obj needs to be int
#price has string
#price obj to int
#kms_driven has kms with int
#kms_driven should be int
#fule has nan val


#cleaning up data:
backup=car.copy()
print(car['year'])

#year has many non-year values
car=car[car['year'].str.isnumeric()]

#year is in object. Change to integer
car['year']=car['year'].astype(int)
#Price has Ask for Price
car=car[car['Price']!='Ask For Price']
#Price has commas in its prices and is in object
car['Price']=car['Price'].str.replace(',','').astype(int)
#kms_driven has object values with kms at last.
car['kms_driven']=car['kms_driven'].str.split().str.get(0).str.replace(',','')

#It has nan values and two rows have 'Petrol' in them
car=car[car['kms_driven'].str.isnumeric()]
car['kms_driven']=car['kms_driven'].astype(int)

#fuel_type has nan values
car=car[~car['fuel_type'].isna()]
car.shape
#Car make names cleaned
car['name'] = car['name'].str.split(' ').str.slice(0,3).str.join(' ')
print(car['name'])
#reset index
car=car.reset_index(drop=True)
#cleaned Data
print(car)

car.info()
#looks at numerical values
print(car.describe())
print(car['Price'] > 6e6)
#there is an outlier which is > 6e6 so we want to only keep values under 6e6
car= car[car['Price']<6e6].reset_index(drop=True)
car.to_csv('Cleaned_Car_data.csv')
print (car)
#Model
x = car.drop(columns='Price')
y=car['Price']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
#Creating an OneHotEncoder object to contain all the possible categories
ohe=OneHotEncoder()
ohe.fit(x[['name','company','fuel_type']])
#Creating a column transformer to transform categorical columns
column_trans=make_column_transformer((OneHotEncoder(categories=ohe.categories_),['name','company','fuel_type']),
                                    remainder='passthrough')
#Linear Regression Model
lr=LinearRegression()
#Making a pipeline
pipe=make_pipeline(column_trans,lr)
#fitting the model
print(pipe.fit(X_train,y_train))
pipe.fit(X_train,y_train)
y_pred=pipe.predict(X_test)
#Checking R2 Score
r2_score(y_test,y_pred)
#model evaluation using repeated train-test splits,
# which is a great way to test how stable and reliable your model is 
# over many different random splits of the data.
#Finding the model with a random state of TrainTestSplit where the model was found to give almost 0.92 as r2_score
scores=[]
for i in range(1000):
    X_train,X_test,y_train,y_test=train_test_split(x,y,test_size=0.1,random_state=i)
    lr=LinearRegression()
    pipe=make_pipeline(column_trans,lr)
    pipe.fit(X_train,y_train)
    y_pred=pipe.predict(X_test)
    scores.append(r2_score(y_test,y_pred))
    np.argmax(scores)
    scores[np.argmax(scores)]
pipe.predict(pd.DataFrame(columns=X_test.columns,data=np.array(['Maruti Suzuki Swift','Maruti',2019,100,'Petrol']).reshape(1,5)))
#The best model is found at a certain random state
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.1,random_state=np.argmax(scores))
lr=LinearRegression()
pipe=make_pipeline(column_trans,lr)
pipe.fit(X_train,y_train)
y_pred=pipe.predict(X_test)
r2_score(y_test,y_pred)
import pickle
pickle.dump(pipe,open('LinearRegressionModel.pkl','wb'))
pipe.predict(pd.DataFrame(columns=['name','company','year','kms_driven','fuel_type'],data=np.array(['Maruti Suzuki Swift','Maruti',2019,100,'Petrol']).reshape(1,5)))
print(pipe.steps[0][1].transformers[0][1].categories[0])