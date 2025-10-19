from __future__ import annotations

import uvicorn

from config import HOST, PORT


if __name__ == "__main__":
    uvicorn.run("api:app", host=HOST or "0.0.0.0", port=PORT or 8000, reload=True)


 