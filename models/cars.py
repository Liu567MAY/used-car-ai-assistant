from sqlalchemy import (
    Column, Integer, String, Float, Numeric, Text, Date, DateTime,
    func, Index, text
)
from sqlalchemy.orm import declarative_base, Mapped, mapped_column
from datetime import datetime, date
from enum import Enum as PyEnum

Base = declarative_base()


class CarStatus(str, PyEnum):
    """车辆状态枚举"""
    FOR_SALE = "在售"
    RESERVED = "预留"
    SOLD = "已售"


class Car(Base):
    """
    车辆信息表 ORM 模型
    """
    __tablename__ = "cars"

    # 主键
    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
        comment="车辆ID"
    )

    # 品牌信息
    brand_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="品牌ID（关联brands表）"
    )
    brand: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="品牌名称（冗余字段，便于搜索）"
    )

    # 车型信息
    model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="车型全称（如：卡罗拉 2022款 1.2T）"
    )

    # 年份 - MySQL YEAR 类型映射为 SmallInteger
    year: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="出厂年份"
    )

    # 里程（万公里）
    mileage: Mapped[float] = mapped_column(
        Numeric(5, 1),
        nullable=False,
        comment="里程（万公里）"
    )

    # 售价（万元）
    price: Mapped[float] = mapped_column(
        Numeric(10, 2),
        nullable=False,
        comment="售价（万元）"
    )

    # 状态
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=CarStatus.FOR_SALE.value,
        server_default=text("'在售'"),
        comment="状态：在售/预留/已售"
    )

    # VIN码
    vin: Mapped[str | None] = mapped_column(
        String(17),
        nullable=True,
        comment="车辆识别代码（VIN）"
    )

    # 发动机类型
    engine_type: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="发动机类型"
    )

    # 变速箱类型
    transmission: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="变速箱类型"
    )

    # 排量（L）- DECIMAL(3,1)
    displacement: Mapped[float | None] = mapped_column(
        Numeric(3, 1),
        nullable=True,
        comment="排量（L）"
    )

    # 燃油类型
    fuel_type: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
        comment="燃油类型：汽油/混动/电动"
    )

    # 车辆类型
    car_type: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
        comment="车辆类型：轿车/SUV/MPV"
    )

    # 车身颜色
    color: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
        comment="车身颜色"
    )

    # 内饰颜色
    interior_color: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
        comment="内饰颜色"
    )

    # 过户次数
    owner_count: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        default=1,
        server_default=text("1"),
        comment="过户次数"
    )

    # 上牌日期
    license_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
        comment="上牌日期"
    )

    # 车辆描述
    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="车辆描述"
    )

    # 图片URL（JSON数组格式）
    image_urls: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="图片URL（JSON数组格式）"
    )

    # 所属门店ID
    store_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="所属门店ID"
    )

    # 录入人ID
    created_by: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="录入人ID"
    )

    # 上架日期
    created_at: Mapped[date] = mapped_column(
        Date,
        nullable=False,
        default=date.today,
        server_default=func.current_date(),
        comment="上架日期"
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=func.now,
        server_default=func.now(),
        onupdate=func.now(),
        comment="更新时间"
    )

    # 售出日期
    sold_at: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
        comment="售出日期"
    )

    # 索引（与建表语句对应）
    __table_args__ = (
        Index("idx_brand_id", "brand_id"),
        Index("idx_status", "status"),
        Index("idx_price", "price"),
        Index("idx_year", "year"),
        Index("idx_created_at", "created_at"),
        Index("idx_brand_model", "brand", "model"),
        {"comment": "车辆信息表", "mysql_engine": "InnoDB", "mysql_charset": "utf8mb4",
         "mysql_collate": "utf8mb4_unicode_ci"}
    )

    def __repr__(self) -> str:
        return f"<Car(id={self.id}, brand='{self.brand}', model='{self.model}', price={self.price}, status='{self.status}')>"