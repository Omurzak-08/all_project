from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

avocado_app = FastAPI()

model = joblib.load('avocado_model_forest.pkl')
scaler = joblib.load('avocado_scaler.pkl')


class AvocadoSchema(BaseModel):
    firmness: float
    hue: float
    saturation: float
    brightness: float
    color_category: str
    sound_db: float
    weight_g: float
    size_cm3: float

@avocado_app.post('/predict')
async def predict(avocado: AvocadoSchema):
    print(avocado)
    avocado_dict = avocado.dict()
    print(avocado_dict)

    new_avocado = avocado_dict.pop('color_category')

    avocado_0_or_1 = [
        1 if new_avocado == 'dark green' else 0 ,
        1 if new_avocado == 'green' else 0,
        1 if new_avocado == 'purple' else 0,
    ]

    features = list(avocado_dict.values()) + avocado_0_or_1
    print(features)

    scaled = scaler.transform([features])
    print(model.predict(scaled)[0])
    pred = model.predict(scaled)[0]


    return {"approved": pred}


if __name__ == '__main__':
    uvicorn.run(avocado_app, host='127.0.0.1', port=8000)