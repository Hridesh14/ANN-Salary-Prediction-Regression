import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

model = tf.keras.models.load_model('regressor.h5')

with open('LabelEncoderGender.pkl','rb') as label:
    gender_encoder = pickle.load(label)

with open('OneHotEncoder_geo.pkl','rb') as onehot:
    geography_encoder = pickle.load(onehot)

with open('Scaller.pkl','rb') as sclr:
    scaler = pickle.load(sclr)


## use streamlit
st.title('Estimated Salary prediction ')

## User input
Geography = st.selectbox('Geography', geography_encoder.categories_[0])
gender =    st.selectbox('Gender',gender_encoder.classes_)
age =  st.slider('Age',18,92)
balance = st.number_input('Balance')
credit_score=st.number_input('credit score')
Exited = st.selectbox('Exited',[0,1])
tenure = st.slider('Tenure',0,10)
no_of_products = st.slider('Number of Product',1,4)
has_cr_card = st.selectbox('Has Credit Card',[0,1])
is_active_member = st.selectbox('IS Active Member',[0,1])

##prepare input data 
input_data = pd.DataFrame({
    'CreditScore':[credit_score],
    'Gender':[gender_encoder.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[no_of_products],
    'HasCrCard':[has_cr_card],
    'IsActiveMember':[is_active_member],
    'Exited':[Exited]
})

#one hot encoding
geo_encoded = geography_encoder.transform([[Geography]]).toarray()
geo_encodeddf= pd.DataFrame(geo_encoded,columns=geography_encoder.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data.reset_index(drop=True), geo_encodeddf],axis=1)

input_data_scaled = scaler.transform(input_data)

predict = model.predict(input_data_scaled)
pred_provba = predict[0][0]

st.write(f'Estimated Salary:{pred_provba:.2f}')
