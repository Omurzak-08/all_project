from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

app = FastAPI()

model = joblib.load('mushroom_model.pkl')
scaler = joblib.load('mushrom_scaler.pkl')



class MushroomFeatures(BaseModel):
    cap_shape: str
    cap_surface: str
    cap_color: str
    bruises: str
    odor: str
    gill_attachment: str
    gill_spacing: str
    gill_size: str
    gill_color: str
    stalk_shape: str
    stalk_root: str
    stalk_surface_above_ring: str
    stalk_surface_below_ring: str
    stalk_color_above_ring: str
    stalk_color_below_ring: str
    veil_type: str
    veil_color: str
    ring_number: str
    ring_type: str
    spore_print_color: str
    population: str
    habitat: str




@app.post('/predict')
async def predict(person: MushroomFeatures):
    person_dict = person.dict()

    new_cap_shape = person_dict.pop('cap_shape')

    cap_shape_0_or_1 = [
        1 if new_cap_shape == 'c' else 0,
        1 if new_cap_shape == 'f' else 0,
        1 if new_cap_shape == 'k' else 0,
        1 if new_cap_shape == 's' else 0,
        1 if new_cap_shape == 'x' else 0,
    ]

    new_cap_surface = person_dict.pop('cap_surface')

    cap_surface_0_or_1 = [
        1 if new_cap_surface == 'g' else 0,
        1 if new_cap_surface == 's' else 0,
        1 if new_cap_surface == 'y' else 0,
    ]


    new_cap_color = person_dict.pop('cap_color')

    cap_color_0_or_1 = [
        1 if new_cap_color == 'c' else 0,
        1 if new_cap_color == 'e' else 0,
        1 if new_cap_color == 'g' else 0,
        1 if new_cap_color == 'n' else 0,
        1 if new_cap_color == 'p' else 0,
        1 if new_cap_color == 'r' else 0,
        1 if new_cap_color == 'u' else 0,
        1 if new_cap_color == 'w' else 0,
        1 if new_cap_color == 'y' else 0,
    ]


    new_bruises = person_dict.pop('bruises')

    bruises_0_or_1 = [
        1 if new_bruises == 't' else 0,
    ]


    new_odor = person_dict.pop('odor')

    odor_0_or_1 = [
        1 if new_odor == 'c' else 0,
        1 if new_odor == 'f' else 0,
        1 if new_odor == 'l' else 0,
        1 if new_odor == 'm' else 0,
        1 if new_odor == 'n' else 0,
        1 if new_odor == 'p' else 0,
        1 if new_odor == 's' else 0,
        1 if new_odor == 'y' else 0,
    ]


    new_gill_attachment = person_dict.pop('gill_attachment')

    gill_attachment_0_or_1 = [
        1 if new_gill_attachment == 'f' else 0,
    ]


    new_gill_spacing = person_dict.pop('gill_spacing')

    gill_spacing_0_or_1 = [
        1 if new_gill_spacing == 'w' else 0,
    ]


    new_gill_size = person_dict.pop('gill_size')

    gill_size_0_or_1 = [
        1 if new_gill_size == 'n' else 0,
    ]



    new_gill_color = person_dict.pop('gill_color')

    gill_color_0_or_1 = [
        1 if new_gill_color == 'e' else 0,
        1 if new_gill_color == 'g' else 0,
        1 if new_gill_color == 'h' else 0,
        1 if new_gill_color == 'k' else 0,
        1 if new_gill_color == 'n' else 0,
        1 if new_gill_color == 'o' else 0,
        1 if new_gill_color == 'p' else 0,
        1 if new_gill_color == 'r' else 0,
        1 if new_gill_color == 'u' else 0,
        1 if new_gill_color == 'w' else 0,
        1 if new_gill_color == 'y' else 0,
    ]



    new_stalk_shape = person_dict.pop('stalk_shape')

    stalk_shape_0_or_1 = [
        1 if new_stalk_shape == 't' else 0,
    ]



    new_stalk_root = person_dict.pop('stalk_root')

    stalk_root_0_or_1 = [
        1 if new_stalk_root == 'c' else 0,
        1 if new_stalk_root == 'e' else 0,
        1 if new_stalk_root == 'r' else 0,
    ]

    new_stalk_surface_above_ring = person_dict.pop('stalk_surface_above_ring')

    stalk_surface_above_ring_0_or_1 = [
        1 if new_stalk_surface_above_ring == 'k' else 0,
        1 if new_stalk_surface_above_ring == 's' else 0,
        1 if new_stalk_surface_above_ring == 'y' else 0,
    ]


    new_stalk_surface_below_ring = person_dict.pop('stalk_surface_below_ring')

    stalk_surface_below_ring_0_or_1 = [
        1 if new_stalk_surface_below_ring == 'k' else 0,
        1 if new_stalk_surface_below_ring == 's' else 0,
        1 if new_stalk_surface_below_ring == 'y' else 0,
    ]


    new_stalk_color_above_ring = person_dict.pop('stalk_color_above_ring')

    stalk_color_above_ring_0_or_1 = [
        1 if new_stalk_color_above_ring == 'c' else 0,
        1 if new_stalk_color_above_ring == 'e' else 0,
        1 if new_stalk_color_above_ring == 'g' else 0,
        1 if new_stalk_color_above_ring == 'n' else 0,
        1 if new_stalk_color_above_ring == 'o' else 0,
        1 if new_stalk_color_above_ring == 'p' else 0,
        1 if new_stalk_color_above_ring == 'w' else 0,
        1 if new_stalk_color_above_ring == 'y' else 0,
        1 if new_stalk_color_above_ring == 'c' else 0,

    ]

    new_stalk_color_below_ring = person_dict.pop('stalk_color_below_ring')

    stalk_color_below_ring_0_or_1 = [
        1 if new_stalk_color_above_ring == 'e' else 0,
        1 if new_stalk_color_above_ring == 'g' else 0,
        1 if new_stalk_color_above_ring == 'n' else 0,
        1 if new_stalk_color_above_ring == 'o' else 0,
        1 if new_stalk_color_above_ring == 'p' else 0,
        1 if new_stalk_color_above_ring == 'w' else 0,
        1 if new_stalk_color_above_ring == 'y' else 0,
    ]

    new_veil_color = person_dict.pop('veil_color')

    veil_color_0_or_1 = [
        1 if new_veil_color == 'o' else 0,
        1 if new_veil_color == 'w' else 0,
        1 if new_veil_color == 'y' else 0,
    ]

    new_ring_number = person_dict.pop('ring_number')

    ring_number_0_or_1 = [
        1 if new_ring_number == 'o' else 0,
        1 if new_ring_number == 't' else 0,

    ]

    new_ring_type = person_dict.pop('ring_type')

    ring_type_0_or_1 = [
        1 if new_ring_type == 'f' else 0,
        1 if new_ring_type == 'l' else 0,
        1 if new_ring_type == 'n' else 0,
        1 if new_ring_type == 'p' else 0,
    ]


    new_spore_print_color = person_dict.pop('spore_print_color')

    spore_print_color_0_or_1 = [
        1 if new_spore_print_color == 'h' else 0,
        1 if new_spore_print_color == 'k' else 0,
        1 if new_spore_print_color == 'n' else 0,
        1 if new_spore_print_color == 'o' else 0,
        1 if new_spore_print_color == 'r' else 0,
        1 if new_spore_print_color == 'u' else 0,
        1 if new_spore_print_color == 'w' else 0,
        1 if new_spore_print_color == 'y' else 0,
    ]

    new_population = person_dict.pop('population')

    population_0_or_1 = [
        1 if new_population == 'c' else 0,
        1 if new_population == 'n' else 0,
        1 if new_population == 's' else 0,
        1 if new_population == 'v' else 0,
        1 if new_population == 'y' else 0,
    ]


    new_habitat = person_dict.pop('habitat')

    habitat_0_or_1 = [
        1 if new_habitat == 'g' else 0,
        1 if new_habitat == 'l' else 0,
        1 if new_habitat == 'm' else 0,
        1 if new_habitat == 'p' else 0,
        1 if new_habitat == 'u' else 0,
        1 if new_habitat == 'w' else 0,
    ]
    features = [
        cap_shape_0_or_1 + cap_surface_0_or_1 + cap_color_0_or_1 + bruises_0_or_1 + odor_0_or_1 +
        gill_attachment_0_or_1 + gill_spacing_0_or_1 + gill_size_0_or_1 + gill_color_0_or_1 +
        stalk_shape_0_or_1 + stalk_root_0_or_1 + stalk_surface_above_ring_0_or_1 +
        stalk_surface_below_ring_0_or_1 + stalk_color_above_ring_0_or_1 +
        stalk_color_below_ring_0_or_1 + veil_color_0_or_1 + ring_number_0_or_1 + ring_type_0_or_1 +
        spore_print_color_0_or_1 + population_0_or_1 + habitat_0_or_1]

    scaled = scaler.transform(features)
    pred = model.predict(scaled)[0]


    prob = model.predict_proba(scaled)[0][1]

    return {"approved": bool(pred), "probability": round(prob, 2)}

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8001)
