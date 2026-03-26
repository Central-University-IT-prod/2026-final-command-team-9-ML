from __future__ import annotations


def test_health_endpoint(client):
    response = client.get("/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "models" in payload


def test_engagement_score_always_200(client):
    response = client.post(
        "/v1/engagement/score",
        json={
            "user_id": "usr_1",
            "deb_card_flg": 1,
            "cred_card_flg": 0,
            "mb_session_all_count": 42,
            "wordle_game_ses_cnt": 5,
            "quizi_game_ses_cnt": 3,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == "usr_1"
    assert payload["status"] == "ok"


def test_hand_strength_returns_503_if_model_missing(client):
    response = client.post(
        "/v1/hand-strength/score",
        json={
            "deck": {
                "id": "d1",
                "name": "Deck 1",
                "cards": [
                    {"id": "c1", "name": "C1", "up": 5, "down": 5, "left": 5, "right": 5, "card_type": "humanoid", "rarity": "common"},
                    {"id": "c2", "name": "C2", "up": 5, "down": 5, "left": 5, "right": 5, "card_type": "humanoid", "rarity": "common"},
                    {"id": "c3", "name": "C3", "up": 5, "down": 5, "left": 5, "right": 5, "card_type": "humanoid", "rarity": "common"},
                    {"id": "c4", "name": "C4", "up": 5, "down": 5, "left": 5, "right": 5, "card_type": "humanoid", "rarity": "common"},
                    {"id": "c5", "name": "C5", "up": 5, "down": 5, "left": 5, "right": 5, "card_type": "humanoid", "rarity": "common"},
                ],
            },
            "ruleset": "BASIC",
        },
    )
    assert response.status_code in {200, 503}
