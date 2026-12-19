
import pandas as pd
import numpy as np
import pickle

from train import prepare_data
from train import build_pipeline

# проверяем готовность данных на небольшом наборе признаков, взятом вручную из первичного датасета
# опираясь на семинарский материал, провяряем размерность данных, правильное выделение целевой переменной и значения переменных
def test_prepare_data():
    data = pd.DataFrame({
        'bedrooms': [1, 3, 2],
        'room_type': ['Entire home/apt', 'Private room', 'Entire home/apt'],
        'price': [251, 73, 147]
    })

    X, y = prepare_data(data)

    assert list(X.columns) == ['bedrooms', 'room_type']
    assert X.shape == (3, 2)
    assert X['bedrooms'].tolist() == [1, 3, 2]
    assert X['room_type'].tolist() == ['Entire home/apt', 'Private room', 'Entire home/apt']
    assert y.tolist() == [251, 73, 147]

# проверяем работу пайплайна: размерность, отсутствие пропусков, наличие всех предсказаний
def test_pipeline():
    X = pd.DataFrame({
        'bedrooms': [1, 2, np.nan, 3],
        'room_type': ['Entire home/apt', 'Private room', 'Private room', 'Entire home/apt']
    })

    y = pd.Series([251, 73, 100, 147])

    pipeline = build_pipeline(X)
    pipeline.fit(X, y)

    transformed = pipeline.named_steps['prepare'].transform(X)
    pred = pipeline.predict(X)

    assert transformed.shape == (4, 3)
    assert not np.isnan(transformed).any()
    assert len(pred) == len(X)

# проверяем корректность сохранения и загрузки пайплайна
def test_save_pipeline(tmp_path):
    X = pd.DataFrame({
        'bedrooms': [1, 2, np.nan, 3],
        'room_type': ['Entire home/apt', 'Private room', 'Private room', 'Entire home/apt']
    })

    y = pd.Series([251, 73, 100, 147])

    pipeline = build_pipeline(X)
    pipeline.fit(X, y)

    pred = pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    with open(model_path, "rb") as file:
        load_pipeline = pickle.load(file)

    load_pred = load_pipeline.predict(X)

    np.testing.assert_allclose(pred, load_pred)

