import json
import random
import re
from typing import List, Dict, Optional
from dataclasses import dataclass

from prompts.recommend import (
    MATCH_REASON_BRAND_TEMPLATE,
    MATCH_REASON_PRICE_BELOW_BUDGET,
    MATCH_REASON_LOW_MILEAGE,
    MATCH_REASON_DEFAULT,
    MATCH_REASON_SEPARATOR,
    CARD_TEMPLATE,
    CARD_DIVIDER,
    CARD_TAGS_SEPARATOR,
)


@dataclass
class Car:
    id: str
    brand: str
    model: str
    year: int
    price: int
    mileage: int
    car_type: str
    fuel_type: str
    color: str
    tags: List[str]
    image_url: str


class RecommendEngine:
    def __init__(self, data_path: str = "data/mock_cars.json"):
        self.cars = self._load_mock_data()

    def _load_mock_data(self) -> List[Car]:
        """模拟车源库（实际应连接数据库/ES）"""
        # 品牌和车型对应关系
        brand_models = {
            "大众": ["朗逸", "帕萨特", "途观", "迈腾"],
            "丰田": ["卡罗拉", "凯美瑞", "RAV4", "汉兰达"],
            "本田": ["雅阁", "思域", "CR-V", "奥德赛"],
            "比亚迪": ["汉EV", "秦PLUS", "宋PLUS", "海豚"],
            "特斯拉": ["Model 3", "Model Y", "Model S"],
            "宝马": ["3系", "5系", "X3", "X5"],
            "奔驰": ["C级", "E级", "GLC", "GLE"]
        }
        types = ["轿车", "SUV", "MPV"]
        fuels = ["汽油", "混动", "纯电"]
        colors = ["白色", "黑色", "银色", "红色"]

        cars = []
        for i in range(50):
            brand = random.choice(list(brand_models.keys()))
            model = random.choice(brand_models[brand])
            year = random.randint(2018, 2024)
            price = random.randint(5, 35) * 10000
            mileage = random.randint(1, 10) * 10000
            car_type = random.choice(types)
            fuel_type = random.choice(fuels)
            color = random.choice(colors)

            cars.append(Car(
                id=f"car_{i:03d}",
                brand=brand,
                model=model,
                year=year,
                price=price,
                mileage=mileage,
                car_type=car_type,
                fuel_type=fuel_type,
                color=color,
                tags=["准新车", "无事故", "个人一手"] if mileage < 30000 else ["性价比高"],
                image_url=f"https://example.com/car_{i}.jpg"
            ))
        return cars

    def _normalize_budget(self, value) -> Optional[int]:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, (int, float)):
            return int(value)
        if not isinstance(value, str):
            return None
        text = value.strip()
        match = re.search(r"(\d+(?:\.\d+)?)\s*万", text)
        if match:
            return int(float(match.group(1)) * 10000)
        match = re.search(r"^\d+(?:\.\d+)?$", text)
        if match:
            number = float(text)
            return int(number * 10000) if number < 1000 else int(number)
        return None

    def recommend(self, preference: Dict) -> List[Dict]:
        """根据偏好过滤并排序"""
        preference = dict(preference or {})
        budget_max = self._normalize_budget(preference.get("budget_max"))
        budget_min = self._normalize_budget(preference.get("budget_min"))
        if budget_max is not None:
            preference["budget_max"] = budget_max
        else:
            preference.pop("budget_max", None)
        if budget_min is not None:
            preference["budget_min"] = budget_min
        else:
            preference.pop("budget_min", None)

        results = []
        for car in self.cars:
            score = 0
            match = True

            # 预算匹配（核心权重）
            if preference.get("budget_max"):
                if car.price > preference["budget_max"]:
                    match = False
                else:
                    score += (preference["budget_max"] - car.price) / preference["budget_max"] * 30

            if preference.get("budget_min") and car.price < preference["budget_min"]:
                match = False

            # 品牌匹配
            if preference.get("brand") and car.brand == preference["brand"]:
                score += 25

            # 车型匹配
            if preference.get("car_type") and car.car_type == preference["car_type"]:
                score += 15

            # 能源类型
            if preference.get("fuel_type") and car.fuel_type == preference["fuel_type"]:
                score += 15

            # 用途推断（家用→空间大/轿车，通勤→省油/小排量）
            if preference.get("usage") == "家用" and car.car_type in ["SUV", "MPV"]:
                score += 10
            elif preference.get("usage") == "通勤" and car.car_type == "轿车":
                score += 10

            # 车龄
            if preference.get("year_min") and car.year >= preference["year_min"]:
                score += 10

            if match:
                results.append({
                    "car": car,
                    "score": score,
                    "match_reason": self._generate_reason(car, preference)
                })

        # 按分数排序，返回前5
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:5]

    def _generate_reason(self, car: Car, pref: Dict) -> str:
        """生成推荐理由"""
        reasons = []
        if pref.get("brand") and car.brand == pref["brand"]:
            reasons.append(MATCH_REASON_BRAND_TEMPLATE.format(brand=car.brand))
        if car.price <= pref.get("budget_max", 999999) * 0.8:
            reasons.append(MATCH_REASON_PRICE_BELOW_BUDGET)
        if car.mileage < 30000:
            reasons.append(MATCH_REASON_LOW_MILEAGE)
        return MATCH_REASON_SEPARATOR.join(reasons) if reasons else MATCH_REASON_DEFAULT

    def format_card(self, result: Dict) -> str:
        """生成卡片式推荐消息"""
        car = result["car"]
        return CARD_TEMPLATE.format(
            brand=car.brand,
            model=car.model,
            year=car.year,
            price_wan=f"{car.price / 10000:.1f}",
            fuel_type=car.fuel_type,
            color=car.color,
            mileage_wan=f"{car.mileage / 10000:.1f}",
            tags=CARD_TAGS_SEPARATOR.join(car.tags),
            match_reason=result["match_reason"],
            divider=CARD_DIVIDER,
        )