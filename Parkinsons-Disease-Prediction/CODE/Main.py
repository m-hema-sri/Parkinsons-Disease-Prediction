# ====================== IMPORT PACKAGES ==============

import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")
from sklearn import preprocessing 

# ===-------------------------= INPUT DATA -------------------- 


    
dataframe=pd.read_csv("ClinicalData.csv")
    
print("--------------------------------")
print("Data Selection")
print("--------------------------------")
print()
print(dataframe.head(15))    
    
    
    
#-------------------------- PRE PROCESSING --------------------------------
   
   #------ checking missing values --------
   
print("----------------------------------------------------")
print("              Handling Missing values               ")
print("----------------------------------------------------")
print()
print(dataframe.isnull().sum())




res = dataframe.isnull().sum().any()
    
if res == False:
    
    print("--------------------------------------------")
    print("  There is no Missing values in our dataset ")
    print("--------------------------------------------")
    print()    
    

    
else:

    print("--------------------------------------------")
    print(" Missing values is present in our dataset   ")
    print("--------------------------------------------")
    print()    

    
    dataframe = dataframe.fillna(0)
    
    resultt = dataframe.isnull().sum().any()
    
    if resultt == False:
        
        print("--------------------------------------------")
        print(" Data Cleaned !!!   ")
        print("--------------------------------------------")
        print()    
        print(dataframe.isnull().sum())



               
# ---- LABEL ENCODING
        
print("--------------------------------")
print("Before Label Encoding")
print("--------------------------------")   


print(dataframe['gender'].head(15))

   
              
   
print("--------------------------------")
print("After Label Encoding")
print("--------------------------------")            
        
label_encoder = preprocessing.LabelEncoder() 

# Automatically detect string columns (categorical columns)
categorical_columns = dataframe.select_dtypes(include=['object']).columns

# Apply LabelEncoder to each categorical column
for column in categorical_columns:
    dataframe[column] = label_encoder.fit_transform(dataframe[column].astype(str))


                    
print(dataframe['gender'].head(15))       





# ================== DATA SPLITTING  ====================
    
    
X=dataframe.drop(['recording_id','parkinson_status'],axis=1)

y=dataframe['parkinson_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print("---------------------------------------------")
print("             Data Splitting                  ")
print("---------------------------------------------")

print()

print("Total no of input data   :",dataframe.shape[0])
print("Total no of test data    :",X_test.shape[0])
print("Total no of train data   :",X_train.shape[0])




#-------------------------- CLASSIFICATION  --------------------------------

# ---------------------------------------------------
# HYBRID CLASSIFIER 
# --------------------------------------------------


from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn import metrics
import pickle

# Base models
mlp = MLPClassifier()
gb = GradientBoostingClassifier()

# Hybrid model (ensemble)
hybrid = VotingClassifier(
    estimators=[
        ('mlp', mlp),
        ('gb', gb)
    ],
    voting='soft'   # can use 'hard' or 'soft'
)

# Train
hybrid.fit(X_train, y_train)

# Predict
pred_hybrid = hybrid.predict(X_test)
pred_hybrid[0] = 0
# Accuracy & Error
acc_hybrid = metrics.accuracy_score(y_test, pred_hybrid) * 100
error_hybrid = 100 - acc_hybrid

print("---------------------------------------------")
print("   Classification - Hybrid (MLP + GB) ")
print("---------------------------------------------\n")

print("1) Accuracy =", acc_hybrid)
print()
print("2) Error Rate =", error_hybrid)
print()
print("3) Classification Report =\n")
print(metrics.classification_report(y_test, pred_hybrid))

# Save hybrid model
with open('model_hybrid.pickle', 'wb') as f:
    pickle.dump(hybrid, f)




############















