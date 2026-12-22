import csv
import io
import json

LOW = 5


def load(text):
    items = []
    for row in csv.DictReader(io.StringIO(text)):
        item = {
            "sku": row["sku"].strip().upper(),
            "name": row["name"].strip(),
            "count": int(row["count"]),
            "price": round(float(row["price"]), 2),
            "shelf": row.get("shelf") or "none",
        }
        items.append(item)
    return items


def find(items, sku):
    for item in items:
        if item["sku"] == sku.upper():
            return item
    return None


def add(items, sku, name, count, price, shelf="none"):
    item = find(items, sku)
    if item is not None:
        item["count"] += count
        return item
    item = {"sku": sku.upper(), "name": name, "count": count, "price": price, "shelf": shelf}
    items.append(item)
    return item


def take(items, sku, count):
    item = find(items, sku)
    if item is None:
        raise KeyError(sku)
    if count <= 0:
        raise ValueError("count must be positive")
    if item["count"] < count:
        raise ValueError("not enough in stock")
    item["count"] -= count
    return item["count"]


def low(items, limit=LOW):
    result = []
    for item in items:
        if item["count"] <= limit:
            result.append(item["sku"])
    return sorted(result)


def value(items):
    total = 0
    for item in items:
        total += item["count"] * item["price"]
    return round(total, 2)


def by_shelf(items):
    shelves = {}
    for item in items:
        shelves.setdefault(item["shelf"], []).append(item["sku"])
    for skus in shelves.values():
        skus.sort()
    return shelves


def discount(items, percent, shelf=None):
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    changed = 0
    for item in items:
        if shelf is None or item["shelf"] == shelf:
            item["price"] = round(item["price"] * (100 - percent) / 100, 2)
            changed += 1
    return changed


def report(items):
    lines = ["SKU     COUNT    PRICE  NAME"]
    for item in sorted(items, key=lambda item: item["sku"]):
        mark = "*" if item["count"] <= LOW else " "
        lines.append(f"{item['sku']:<7}{mark}{item['count']:>5} {item['price']:>8.2f}  {item['name']}")
    lines.append(f"total {value(items):.2f}")
    return "\n".join(lines)


def save(items):
    return json.dumps(sorted(items, key=lambda item: item["sku"]), indent=2)


def restore(text):
    items = json.loads(text)
    for item in items:
        if set(item) != {"sku", "name", "count", "price", "shelf"}:
            raise ValueError("bad item")
    return items
