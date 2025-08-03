from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

avocado_app = FastAPI()

model = joblib.load('students_model.pkl')
scaler = joblib.load('students_scaler.pkl')


class StudentsSchema(BaseModel):
    math_score: int
    writing_score: int
    gender_male: str
    race_ethnicity_group: str
    parental_level_of_education_bachelor: str
    lunch: str
    test_preparation_course: str


@avocado_app.post('/predict')
async def predict(student: StudentsSchema):
    print(student)
    student_dict = student.dict()
    print(student_dict)

    new_group = student_dict.pop('race_ethnicity_group')

    group_0_or_1 = [
        1 if new_group == 'A' else 0,
        1 if new_group == 'B' else 0,
        1 if new_group == 'C' else 0,
        1 if new_group == 'D' else 0,
        1 if new_group == 'E' else 0,
    ]

    new_level = student_dict.pop('parental_level_of_education_bachelor')

    level_0_or_1 = [
        1 if new_level == "associate's degree" else 0,
        1 if new_level == "bachelor's degree" else 0,
        1 if new_level == "high school" else 0,
        1 if new_level == "master's degree" else 0,
        1 if new_level == "some college" else 0,
        1 if new_level == "some high school" else 0,
    ]

    new_lunch = student_dict.pop('lunch')

    lunch_0_or_1 = [
        1 if new_lunch == 'free/reduced' else 0,
        1 if new_lunch == 'standard' else 0,
    ]

    test  = student_dict.pop('test_preparation_course')

    test_0_or_1 = [
        1 if test == 'none' else 0,
        1 if test == 'completed' else 0
    ]

    gender = student_dict.pop('gender_male')

    gender_0_or_1 = [
        1 if gender == 'male' else 0,
        1 if gender == 'female' else 0
    ]


    math_score = student_dict.pop('math_score')
    writing_score = student_dict.pop('writing_score')

    features = [math_score, writing_score] + group_0_or_1 + level_0_or_1 + lunch_0_or_1 + test_0_or_1 + gender_0_or_1


    scaled = scaler.transform([features])
    print(model.predict(scaled)[0])
    pred = model.predict(scaled)[0]


    return {"approved": pred}


if __name__ == '__main__':
    uvicorn.run(avocado_app, host='127.0.0.1', port=8001)