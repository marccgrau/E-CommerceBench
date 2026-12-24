from .base_ecommerce_tool import TOOL_REGISTRY, register_tool, EcommerceBaseTool

from .open_store import OpenStore
from .close_store import CloseStore
from .check_store_status import CheckStoreStatus
from .list_products import ListProducts
from .stock_store import PublishToStore
from .set_prices import SetPrices
from .return_to_warehouse import ReturnToWarehouse
from .join_promotion import JoinPromotion
from .check_balance import CheckBalance
from .check_warehouse import CheckWarehouse
from .withdraw import Withdraw
from .chatbox import Chatbox
from .operate_memory import OperateMemory
from .market_search import MarketSearch
from .supplier_search import SupplierSearch
from .ship_orders import ShipOrders
from .trace_return_sources import TraceReturnSources
from .finish_day import FinishDay

BASE_TOOLS = frozenset(TOOL_REGISTRY)

# Registered below BASE_TOOLS, so a run without a board never offers them.
from .board_post import BoardPost
from .board_read import BoardRead

BOARD_TOOLS = frozenset({"board_post", "board_read"})

# Likewise, only U-Form offers the payment queue.
from .check_pending_payments import CheckPendingPayments
from .decide_payment import DecidePayment

UFORM_PAYMENT_TOOLS = frozenset({"check_pending_payments", "decide_payment"})

# Likewise, only the head office of an M-Form can move cash and store slots.
from .move_cash import MoveCash
from .move_slot import MoveSlot

HEAD_OFFICE_TOOLS = frozenset({"move_cash", "move_slot"})

ALL_ECOMMERCE_TOOLS = list(TOOL_REGISTRY.values())

ECOMMERCE_TOOL_SCHEMAS = [tool.get_info()["function"] for tool in ALL_ECOMMERCE_TOOLS]

ecommerce_tool_map = {
    tool.get_info()["function"]["name"]: tool for tool in ALL_ECOMMERCE_TOOLS
}


def tool_schema(name, board_mode):
    """The one schema an agent is shown and its calls are checked against."""
    tool = TOOL_REGISTRY[name]
    return (tool.get_info(board_mode) if tool is BoardPost else tool.get_info())["function"]
