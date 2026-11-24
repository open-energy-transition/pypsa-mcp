"""Tool results must be valid JSON, including PyPSA's infinite and NaN defaults."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from fastmcp import Client

from pypsamcp.core import MODELS, convert_to_serializable, mcp


def test_non_finite_floats_become_strings():
    df = pd.DataFrame({"a": [math.inf, -math.inf, math.nan, 1.5]})
    assert convert_to_serializable(df) == [
        {"a": "Infinity"}, {"a": "-Infinity"}, {"a": "NaN"}, {"a": 1.5}
    ]
    s = pd.Series({"x": math.inf, "y": 2.0})
    assert convert_to_serializable(s) == {"x": "Infinity", "y": 2.0}
    assert convert_to_serializable(np.float64("nan")) == "NaN"
    assert convert_to_serializable(np.float64(3.0)) == 3.0


@pytest.fixture(autouse=True)
def _clear_models():
    MODELS.clear()
    yield
    MODELS.clear()


@pytest.mark.asyncio
async def test_component_tables_reach_the_client():
    async with Client(mcp) as client:
        await client.call_tool("create_energy_model", {"model_id": "m"})
        await client.call_tool("add_bus", {"model_id": "m", "bus_id": "b0", "v_nom": 20.0})
        result = await client.call_tool(
            "query_components", {"model_id": "m", "component_type": "Bus"}
        )
    row = result.structured_content["components"][0]
    assert row["v_mag_pu_max"] == "Infinity"
    assert row["v_nom"] == 20.0
    json.dumps(result.structured_content, allow_nan=False)
