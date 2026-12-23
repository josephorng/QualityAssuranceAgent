"""Window-verify poll timings and close-retry limits."""

from __future__ import annotations





# Window-verify polls continuously after actions; deadline is 2.0x of the poll
# base when that base is at least ``_SETTLE_POLL_MULTI_MIN_SECONDS``, else 1.0x.
_SETTLE_POLL_MULTI_MIN_SECONDS = 2.0
# Fixed end-of-step pause when the step has no window_verify assertions.
_FIXED_STEP_GAP_SECONDS = 0.25
_WINDOW_VERIFY_POLL_INTERVAL_SECONDS = 0.1
# Appeared asserts floor the poll settle so 2.0x lands at least at 10s (slow launches).
_APPEARED_POLL_MIN_SECONDS = 5.0
# Disappeared asserts floor a short poll so async closes (e.g. Chrome WM_CLOSE)
# are not judged on a single immediate after-snapshot when settle is 0/None.
_DISAPPEARED_POLL_MIN_SECONDS = 1.0
# After a successful close_windows, a disappeared miss re-closes the matching
# window until the check passes. The wait is at least this long, and stays the
# settle poll deadline when that deadline is already longer.
_DISAPPEARED_CLOSE_RETRY_MIN_SECONDS = 10.0
# Minimum gap between those close attempts, measured in poll sleep time.
_DISAPPEARED_CLOSE_RETRY_INTERVAL_SECONDS = 0.5
