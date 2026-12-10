import sys

import httpx
import pandas as pd
from replay import API_URL, load_data, make_body

end = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-07-15 15:00")
data = load_data(end, end)
body = make_body(data, end)

print(f"sending {len(body['readings'])} readings before {end}")
response = httpx.post(API_URL, json=body, timeout=60)
print(response.status_code, response.json())
