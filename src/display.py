import logging
from src.log import get_handler
from pandas import DataFrame
from IPython.display import display

handler = get_handler()
handler_simple = get_handler(log_type="simple")

log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)

log_simple = logging.getLogger(__name__)
log_simple.handlers[:] = []
log_simple.addHandler(handler_simple)
log_simple.setLevel(logging.DEBUG)


def display_data(data: DataFrame, head_row=3, hide_columns=None):
    log_simple.debug(f"Data dimensions: {data.shape}")
    if hide_columns:
        data = data.drop(columns=hide_columns)

    if head_row == "all":
        display(data)
    else:
        display(data.head(head_row))
