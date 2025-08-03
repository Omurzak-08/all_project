import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

diabets_app = FastAPI()

model = joblib.load('diabetes_model_forest.pkl')
scaler = joblib.load('diabetes_scaler')




class DiabetesSchema(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int
@diabets_app.post('/predict')
async def predict(person: DiabetesSchema):
    person_dict = person.dict()
    features = list(person_dict.values())

    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]

    return {"approved": bool(pred), "probability": round(prob)}


if __name__ == '__main__':
    uvicorn.run(diabets_app, host='127.0.0.1', port=8001)
