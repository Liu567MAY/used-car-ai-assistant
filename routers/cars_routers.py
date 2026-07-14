from typing import Optional

from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from starlette import status

from config.db_conf import get_db
from crud import cars_crud
from crud.cars_crud import add_cars
from schemas.cars_schemas import cars_add, CarsUpdate
from utils import response

router = APIRouter(prefix="/api/cars",tags={"cars"})

# 查询全部二手车
@router.get("/list")
async def get_cars_list(
        status:Optional[str] = None,
        brand_id:Optional[int] = None,
        # price:Optional[float] = None,
        db: AsyncSession = Depends(get_db)
):
    data = await cars_crud.get_cars_list(status,brand_id,db)
    return response.success_response(message = "查询成功",data = data)


#添加二手车
@router.post("/add")
async def add_cars_list(
        data: cars_add,
        db: AsyncSession = Depends(get_db)
):
    await add_cars(data, db)
    return response.success_response(message="添加成功")

@router.delete("/remove")
async def remove_car(
    id: int = Query(...,alias="id"),
    db: AsyncSession = Depends(get_db)
):
    result = await cars_crud.remove_cars(id,db)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail="此车不存在")
    return response.success_response(message="删除成功")

@router.put("/update")
async def update_cat(
    data: CarsUpdate,
    db:AsyncSession = Depends(get_db)
):
    await  cars_crud.update_cars(data,db)
    return response.success_response(message="添加成功")