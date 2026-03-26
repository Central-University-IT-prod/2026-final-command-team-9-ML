from __future__ import annotations

from app.hand_strength.estimator import compute_dpi, CardModel, CardRarity, CardType, DeckModel


def test_compute_dpi_bounds() -> None:
    deck = DeckModel(
        id="d1",
        name="D1",
        cards=[
            CardModel(id="c1", name="c1", up=10, down=10, left=10, right=10, card_type=CardType.HUMANOID, rarity=CardRarity.LEGENDARY),
            CardModel(id="c2", name="c2", up=1, down=1, left=1, right=1, card_type=CardType.HUMANOID, rarity=CardRarity.COMMON),
            CardModel(id="c3", name="c3", up=1, down=1, left=1, right=1, card_type=CardType.HUMANOID, rarity=CardRarity.COMMON),
            CardModel(id="c4", name="c4", up=1, down=1, left=1, right=1, card_type=CardType.HUMANOID, rarity=CardRarity.COMMON),
            CardModel(id="c5", name="c5", up=1, down=1, left=1, right=1, card_type=CardType.HUMANOID, rarity=CardRarity.COMMON),
        ],
    )
    dpi = compute_dpi(deck, 0.5)
    assert 0.0 <= dpi <= 1.0
