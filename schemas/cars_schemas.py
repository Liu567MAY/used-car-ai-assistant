from pydantic import BaseModel


class cars_add(BaseModel):
    brand_id: int
    brand: str
    model: str
    year: int
    mileage: float
    price: float
    status: str = '在售'

    class Config:
        extra = 'ignore'  # 忽略前端多传的字段（如 id）


from pydantic import BaseModel


class CarsUpdate(BaseModel):
    id:int
    brand_id: int
    brand: str
    model: str
    year: int
    mileage: float
    price: float
    status: str = '在售'

    class Config:
        extra = 'ignore'  # 忽略前端多传的字段（如 id）


