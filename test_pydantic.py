
from main import HouseFeatures


def test_valid_house_features():
    house = HouseFeatures(
        MedInc=8.5,
        HouseAge=25.0,
        AveRooms=6.2,
        AveBedrms=1.1,
        Population=1200.0,
        AveOccup=3.0,
        Latitude=37.5,
        Longitude=-122.0
    )

    assert house.MedInc == 8.5
    assert house.HouseAge == 25.0
    assert house.Latitude == 37.5


def test_house_features_model_dump():
    house = HouseFeatures(
        MedInc=8.5,
        HouseAge=25.0,
        AveRooms=6.2,
        AveBedrms=1.1,
        Population=1200.0,
        AveOccup=3.0,
        Latitude=37.5,
        Longitude=-122.0
    )

    data = house.model_dump()

    assert isinstance(data, dict)
    assert len(data) == 8
    assert data["MedInc"] == 8.5
