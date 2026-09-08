import asyncio

from smashgym.env.client import SmashGymClient


def test_match_client_adds_bearer_token():
    client = SmashGymClient("https://example.invalid", token="secret")

    async def inspect():
        async with client._http() as http:
            return http.headers["authorization"]

    assert asyncio.run(inspect()) == "Bearer secret"
