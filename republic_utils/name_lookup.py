import csv
import os
from functools import lru_cache

# Default path to the CSV created earlier
DEFAULT_CSV = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'data', 'source', 'persons_id_name.csv')
)

@lru_cache(maxsize=1)
def _load_mapping(csv_path: str | None = None):
    path = csv_path or DEFAULT_CSV
    mapping = {}
    try:
        with open(path, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Accept columns named 'id' or 'Id_persoon'
                id_val = row.get('id') or row.get('Id_persoon')
                name = row.get('name') or row.get('fullname') or row.get('short_name') or ''
                if id_val is not None and id_val != '':
                    mapping[str(id_val).strip()] = (name or '').strip()
    except FileNotFoundError:
        return {}
    except Exception:
        return {}
    return mapping


def name_for_id(pid, default=None):
    """Return display name for a person id. pid may be int or str."""
    if pid is None:
        return default
    mapping = _load_mapping()
    return mapping.get(str(pid), default)


def map_ids(ids, default=None):
    """Map an iterable of ids to names, preserving order."""
    mapping = _load_mapping()
    return [mapping.get(str(i), default) for i in ids]


__all__ = ["name_for_id", "map_ids"]
