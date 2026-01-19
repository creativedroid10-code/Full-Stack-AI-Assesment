import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier

# Load the dataset

 # load used cars dataset
df = pd.read_csv('Car_processing.csv')
# show first 5 rows
print(df.head())
# show column names
print(df.columns)
# dataset info
print(df.info())
# count each car body type
print(df['BodyType'].value_counts())

# Exploratory Data Analysis (EDA)

# Plot distribution of car body types
plt.figure(figsize=(10, 8))
sns.countplot(x='BodyType',data=df)
plt.xticks(rotation=45)
plt.title('Distribution of Car Body Types')
plt.show()

# Compare engine capacity with body types
plt.figure(figsize=(10, 8))
sns.boxplot(x='BodyType',y ='EngineCapacity' ,data=df)
plt.xticks(rotation=45)
plt.title('Engine Capacity vs Car Body Types')
plt.show()

# Check missing values
print("Missing values in each column:")
print(df.isnull().sum())

# Handle missing values

# Fill numerical columns with median
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in numeric_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical columns with most common value (mode)
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("Missing values after cleaning:")
print(df.isnull().sum())

# Encode target variable

# Convert BodyType (text) into numbers
le = LabelEncoder()

df['BodyType_encoded'] = le.fit_transform(df['BodyType'])

# Show encoding mapping
print("BodyType encoding")
for i,label in enumerate(le.classes_):
    print(label,"->",i)

print(df[['BodyType','BodyType_encoded']].head())

# Split features and target

x = df.drop(['BodyType','BodyType_encoded'], axis=1)
y = df['BodyType_encoded']

print('Features shape:', x.shape)
print('Target shape:', y.shape)

# Scale numerical features
numeric_cols = x.select_dtypes(include = ['int64','float64']).columns

scaler = StandardScaler()
x[numeric_cols] = scaler.fit_transform(x[numeric_cols])

# Convert categorical features to numeric
categorical_cols = x.select_dtypes(include=['object']).columns
print("Categorical columns:",categorical_cols)

# One-hot encoding
x = pd.get_dummies(x,columns = categorical_cols,drop_first=True)

# Train-test split
x_train, x_test , y_train , y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print('train shapes:',x_train.shape)
print('test shapes:',x_test.shape)
print('train shapes:',y_train.shape)
print('test shapes:',y_test.shape)

# Model 1: Logistic Regression

log_model = LogisticRegression(max_iter=1000)
log_model.fit(x_train,y_train)
y_pred = log_model.predict(x_test)

print('LogisticRegression Accuracy')
print(accuracy_score(y_test,y_pred))

print('Classification Report')
print(classification_report(y_test,y_pred))

# Model 2: Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(x_train,y_train)

y_pred_dt = dt_model.predict(x_test)

print('Decision Tree Accuracy:',accuracy_score(y_test,y_pred_dt))
print(classification_report(y_test,y_pred_dt))

# Model Comparison
# Decision Tree model gives higher accuracy compared to Logistic Regression
# Decision Tree performs better for predicting car body type because it can handle non-linear relationships in the data




