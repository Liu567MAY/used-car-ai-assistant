from typing import Optional

from fastapi import Depends, HTTPException
from sqlalchemy import select, and_, delete, update
from sqlalchemy.ext.asyncio import AsyncSession
from models import cars
from config.db_conf import get_db
from models.cars import Car
from schemas.cars_schemas import cars_add, CarsUpdate
from datetime import datetime, date

async def get_cars_list(
    status: Optional[str] = None,
    brand_id: Optional[int] = None,
    # price: Optional[float] = None,
    db: AsyncSession = Depends(get_db)
):
    query = select(Car)
    filters = []

    if status is not None:
        filters.append(Car.status == status)

    if brand_id is not None:
        filters.append(Car.brand_id == brand_id)

    # if price is not None:
    #     filters.append(Car.price <= price)  # 假设传的是最高价格

    if filters:
        query = query.where(and_(*filters))

    result = await db.execute(query)
    return result.scalars().all()

async def add_cars(
        data: cars_add,
        db : AsyncSession = Depends(get_db)
):
    car = Car(brand_id = data.brand_id, brand=data.brand,model = data.model,year = data.year,mileage = data.mileage,price = data.price,status = data.status,
    created_at = date.today(),  # ← 手动传
    updated_at = datetime.now()
    )
    db.add(car)
    await db.commit()
    await db.refresh(car)


async def remove_cars(id: int,db:AsyncSession =Depends(get_db)):
    stmt = delete(Car).where(Car.id == id)
    await db.execute(stmt)
    await db.commit()
    return True

async def update_cars(data: CarsUpdate,db:AsyncSession = Depends(get_db)):
    query = update(Car).where(Car.id == data.id).values(**cars_update.model_dump(
        exclude_unset=True,
        exclude_none=True
    ))
    result = await db.execute(query)
    await db.commit()
    if result.rowcount == 0:
        raise HTTPException(status_code=404,detail="车子不存在")
