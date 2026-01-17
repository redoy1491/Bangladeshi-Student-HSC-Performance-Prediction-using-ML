import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

#Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

#Regression
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor,VotingRegressor, StackingRegressor

#Classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier,VotingClassifier, StackingClassifier

#Metrics
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

df = pd.read_csv('bangladesh_student_performance.csv')

#Drop Date columns
if 'date' in df.columns:
    df.drop('date', axis=1, inplace=True)

#sepearate x and y
x = df.drop('hsc_result', axis=1)
y = df['hsc_result']

#pipeline
#for numerical

num_pipeline = Pipeline(
    steps = [
        ('imputer',SimpleImputer(strategy = 'median')),
        ('scaler',StandardScaler())
    ]
)

#for categorical
cat_pipeline = Pipeline(
    steps = [
        ('imputer',SimpleImputer(strategy = 'most_frequent')),
        ('onehot',OneHotEncoder(handle_unknown='ignore'))
    ]
)

#combine them
preprocessor = ColumnTransformer(
    transformers = [
        ('num_pipeline',num_pipeline,x.select_dtypes(include = np.number).columns),
        ('cat_pipeline',cat_pipeline,x.select_dtypes(exclude = np.number).columns)
    ]
)

#Train Fandomforest Model
rf_model = RandomForestRegressor(
    n_estimators = 200,
    max_depth = 10,
    min_samples_split = 2,
    random_state = 42,
    n_jobs = -1
)

rf_pipeline = Pipeline(
    steps = [
        ('preprocessor',preprocessor),
        ('model',rf_model)
    ]
)

#train test Split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

rf_pipeline.fit(x_train,y_train)

y_pred=rf_pipeline.predict(x_test)

rmse = np.sqrt(mean_squared_error(y_test,y_pred))
print('RMSE: ',rmse)
print('R2 Score: ',r2_score(y_test,y_pred))

#save random forest model
filename = 'random_search.pkl'
with open(filename,'wb') as file:
  pickle.dump(rf_pipeline,file)


print('\nRandomForest Model Trained Successfully and saved in pkl file')