"""使 tests 可以 import 项目根下的 cadm 包。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
