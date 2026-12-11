from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List
from engine import SIGN_CATALOG, SessionEvaluator

app = FastAPI(title="SignSense AI API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

user_progress: Dict[str, Dict] = {
    sign_id: {"attempts": 0, "best_score": 0.0, "mastered": False}
    for sign_id in SIGN_CATALOG
}
shared_evaluator = SessionEvaluator(window_size=30)


class CustomSignPayload(BaseModel):
    name: str
    frames: List[List[float]]


@app.get("/api/v1/signs")
def list_signs():
    items = [
        {
            "id": v["id"],
            "title": v["title"],
            "difficulty": v["difficulty"],
            "tip": v["tip"],
            "progress": user_progress.get(v["id"], {"attempts": 0, "best_score": 0.0, "mastered": False}),
        }
        for v in SIGN_CATALOG.values()
    ]
    for custom_id in shared_evaluator.custom_signs:
        if custom_id not in SIGN_CATALOG:
            items.append({
                "id": custom_id,
                "title": custom_id.replace("_", " ").title(),
                "difficulty": "Custom",
                "tip": "User-recorded custom sign trajectory.",
                "progress": user_progress.get(custom_id, {"attempts": 0, "best_score": 0.0, "mastered": False}),
            })
    return {"signs": items}


@app.post("/api/v1/custom-signs")
def create_custom_sign(payload: CustomSignPayload):
    saved = shared_evaluator.save_custom_sign(payload.name, payload.frames)
    user_progress[saved["id"]] = {"attempts": 0, "best_score": 0.0, "mastered": False}
    return {"status": "created", "sign": saved}


@app.get("/api/v1/analytics")
def get_analytics():
    total = len(user_progress)
    mastered = sum(1 for v in user_progress.values() if v["mastered"])
    avg_best = round(
        sum(v["best_score"] for v in user_progress.values()) / max(total, 1), 1
    )
    return {
        "total_signs": total,
        "mastered_signs": mastered,
        "average_best_score": avg_best,
        "breakdown": user_progress,
    }


@app.websocket("/ws/practice")
async def websocket_practice(websocket: WebSocket):
    await websocket.accept()
    evaluator = SessionEvaluator(window_size=30)
    evaluator.custom_signs = shared_evaluator.custom_signs

    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action", "stream")

            if action == "reset":
                evaluator.reset()
                await websocket.send_json({"status": "reset"})
                continue

            target_sign = data.get("sign_id", "hello")
            mode = data.get("mode", "practice")
            landmarks = data.get("landmarks", [])
            result = evaluator.push_frame(landmarks, target_sign, mode=mode)

            if result.get("status") == "evaluated":
                prog = user_progress.setdefault(
                    target_sign, {"attempts": 0, "best_score": 0.0, "mastered": False}
                )
                prog["attempts"] += 1
                if result["score"] > prog["best_score"]:
                    prog["best_score"] = result["score"]
                if result["passed"]:
                    prog["mastered"] = True

            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass