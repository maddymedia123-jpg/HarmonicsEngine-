import unittest
from unittest.mock import patch

import pandas as pd

from bat_engine import select_closest_exchange
from turso_store import sync_logbook_outcomes
from trade_monitor import (
    create_locked_trade,
    evaluate_sl_and_tp_posture,
    should_keep_trade_active,
    update_trade_hit_status,
)


class TradeMonitorTests(unittest.TestCase):
    def test_binance_usdm_is_primary_when_available(self) -> None:
        frames = {
            "Binance USD-M": pd.DataFrame({"close": [110.0]}),
            "OKX": pd.DataFrame({"close": [100.1]}),
        }

        selected, source, _, _ = select_closest_exchange(frames, binance_ref=100.0)

        self.assertEqual(source, "Binance USD-M")
        self.assertEqual(float(selected["close"].iloc[-1]), 110.0)

    def test_locked_trade_keeps_signal_levels_and_starts_unhit(self) -> None:
        signal = {
            "coin": "APT",
            "timeframe": "2H",
            "pattern_type": "BULLISH",
            "entry_d": 100.25,
            "sl": 95.5,
            "tp1": 110.75,
            "tp2": 120.5,
            "tp3": 130.25,
            "tp1_hit": True,
            "tp2_hit": True,
            "tp3_hit": True,
            "sl_hit": True,
            "closed_ts": 1000.0,
            "exit_reason": "SL HIT",
        }

        trade = create_locked_trade(signal, baseline_price=100.0, locked_ts=1234.0)

        for field in ("entry_d", "sl", "tp1", "tp2", "tp3"):
            self.assertEqual(trade[field], signal[field])
        for flag in ("tp1_hit", "tp2_hit", "tp3_hit", "sl_hit"):
            self.assertFalse(trade[flag])
        self.assertNotIn("closed_ts", trade)
        self.assertNotIn("exit_reason", trade)
        self.assertEqual(trade["last_monitor_price"], 100.0)

        update_trade_hit_status(trade, 109.0)
        self.assertFalse(trade["tp1_hit"])
        update_trade_hit_status(trade, 110.75)
        self.assertTrue(trade["tp1_hit"])
        self.assertFalse(trade["tp2_hit"])

    def test_sl_hit_is_visible_and_trade_stays_active(self) -> None:
        trade = create_locked_trade(
            {
                "pattern_type": "BULLISH",
                "entry_d": 100.0,
                "sl": 95.0,
                "tp1": 110.0,
                "tp2": 120.0,
                "tp3": 130.0,
            },
            baseline_price=100.0,
            locked_ts=1234.0,
        )

        update_trade_hit_status(trade, 95.0)

        mode, _, _ = evaluate_sl_and_tp_posture(trade)
        self.assertEqual(mode, "SL HIT")
        self.assertTrue(should_keep_trade_active(trade, now_ts=100000.0, post_exit_grace_hrs=0.0))

    def test_bearish_targets_require_post_lock_downward_crossing(self) -> None:
        trade = create_locked_trade(
            {
                "pattern_type": "BEARISH",
                "entry_d": 100.0,
                "sl": 105.0,
                "tp1": 90.0,
                "tp2": 80.0,
                "tp3": 70.0,
            },
            baseline_price=100.0,
            locked_ts=1234.0,
        )

        update_trade_hit_status(trade, 91.0)
        self.assertFalse(trade["tp1_hit"])
        update_trade_hit_status(trade, 90.0)
        self.assertTrue(trade["tp1_hit"])
        self.assertFalse(trade["sl_hit"])

    def test_unlocked_logbook_signal_does_not_use_current_spot_as_a_hit(self) -> None:
        record = {
            "coin": "APT",
            "timeframe": "2H",
            "pattern_type": "BULLISH",
            "tp1": 110.0,
            "tp2": 120.0,
            "tp3": 130.0,
            "sl": 95.0,
            "tp1_hit": False,
            "tp2_hit": False,
            "tp3_hit": False,
            "sl_hit": False,
            "outcome": "TRACKING",
        }

        with patch("turso_store._persist_logbook"):
            result = sync_logbook_outcomes([record], [])

        self.assertFalse(result[0]["tp1_hit"])
        self.assertEqual(result[0]["outcome"], "TRACKING")


if __name__ == "__main__":
    unittest.main()
