from flask import Flask, render_template, request
import pandas as pd
import pickle

import numpy as np


app = Flask(__name__)



# Load your trained model
model = pickle.load(open('RFModel.pkl', 'rb'))



@app.route('/')
def home():
    
     return render_template('index.html')
    
    


       
@app.route('/predict', methods=['POST'])
def predict():
    try:
       AT = float(request.form.get('AT'))
       AP = float(request.form.get('AP'))
       AH = float(request.form.get('AH'))
       AFDP = float(request.form.get('AFDP'))
       GTEP= float(request.form.get('GTEP'))
       TIT = float(request.form.get('TIT'))
       TAT =float(request.form.get('TAT'))
       TEY = float(request.form.get('TEY'))
       CDP = float(request.form.get('CDP'))
       
       
       
       
       
       

       

       

       features = pd.DataFrame([[AT,
            AP, AH, AFDP,GTEP,TIT,TAT,
              TEY,CDP
            ]], columns=['AT','AP',
            'AH','AFDP', 'GTEP', 'TIT', 'TAT',
             'TEY','CDP']) 
             
              

       
   

           

      

        # ✅ Do NOT encode manually
       
        # ✅ Let model pipeline handle encoding
       prediction = model.predict(features)[0]

       return f" Carbon monoxide emiission rate is  : {round(prediction, 5)}"

    except Exception as e:
        raise e

       
       

















       


if __name__ == '__main__':
    app.run(debug=True)
