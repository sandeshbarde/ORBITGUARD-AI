import { test, expect } from '@playwright/test';

test.describe('4D WebGL Conjunction Viewer', () => {
  test('loads the page and renders the WebGL canvas in 4D RTN Conjunction Viewer mode', async ({ page }) => {
    await page.goto('http://localhost:5173');

    const viewerTab = page.getByRole('button', { name: /4D RTN Conjunction Viewer/i });
    await expect(viewerTab).toBeVisible();
    await viewerTab.click();

    const canvas = page.locator('canvas');
    await expect(canvas.first()).toBeVisible();

    const box = await canvas.first().boundingBox();
    expect(box).not.toBeNull();
    expect(box!.width).toBeGreaterThan(0);
    expect(box!.height).toBeGreaterThan(0);
  });
});
