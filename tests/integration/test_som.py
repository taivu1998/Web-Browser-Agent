import unittest

from playwright.async_api import async_playwright

from src.agent import SOM_JS


class SomIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_som_clears_stale_ids_between_passes(self):
        try:
            async with async_playwright() as playwright_instance:
                browser = await playwright_instance.chromium.launch(headless=True)
        except Exception as exc:
            self.skipTest(f"Playwright browser unavailable in this environment: {exc}")
            return

        try:
            page = await browser.new_page()
            await page.set_content('<button id="a">A</button><button id="b">B</button>')
            await page.evaluate(SOM_JS)
            await page.evaluate(
                """
                () => {
                    document.getElementById('a').style.display = 'none';
                    const c = document.createElement('button');
                    c.id = 'c';
                    c.textContent = 'C';
                    document.body.appendChild(c);
                }
                """
            )
            await page.evaluate(SOM_JS)

            tagged_ids = await page.eval_on_selector_all(
                "[data-agent-tagged='true']",
                "(els) => els.map((el) => ({id: el.id, agentId: el.getAttribute('data-agent-id')}))",
            )

            self.assertEqual(len(tagged_ids), 2)
            self.assertEqual({item["id"] for item in tagged_ids}, {"b", "c"})
            self.assertEqual({item["agentId"] for item in tagged_ids}, {"1", "2"})
        finally:
            await browser.close()


if __name__ == "__main__":
    unittest.main()
