import { test, expect } from "@playwright/test";
import { randomUUID } from "node:crypto";
test.use({ launchOptions: { executablePath: process.env.CHROMIUM } });
test("train Iris, predict, deploy and revoke", async ({ page }) => {
  test.setTimeout(150000);
  await page.goto(process.env.APP_URL || "http://127.0.0.1:3001");
  await page.getByLabel("Email").fill(randomUUID() + "@example.org");
  await page.getByLabel("Password").fill(randomUUID());
  const click = (name: string) =>
    page.getByRole("button", { name, exact: true }).click();
  const nav = (name: string) =>
    page
      .getByRole("navigation")
      .getByRole("button", { name, exact: true })
      .click();
  await click("Create account");
  await page.getByLabel("Project name").fill("Iris experiment");
  await click("Create new project");
  await click("Add sample");
  await expect(page.getByText("Added to this project.")).toBeVisible({
    timeout: 30000,
  });
  await page
    .getByText(/150 rows/)
    .first()
    .click();
  await click("Explore data");
  await click("Explore & prepare");
  await expect(page.getByText("Column statistics and warnings")).toBeVisible();
  await nav("Train model");
  await page.getByLabel("Target column").selectOption("species");
  await click("Open visual pipeline");
  await click("Disconnect all");
  await expect(
    page.getByRole("button", { name: "Start training", exact: true }),
  ).toBeDisabled();
  await click("Restore layout & links");
  await click("Start training");
  await expect(page.getByText("Held-out test metrics")).toBeVisible({
    timeout: 55000,
  });
  await page.getByText("Health & compute estimates").click();
  await expect(page.getByText(/Model health ·/)).toBeVisible();
  await page.getByText("Subgroup fairness · held-out test set").click();
  await page.getByLabel("Group by").selectOption({ index: 1 });
  await click("Compare groups");
  await expect(
    page.getByText(/Observed differences do not establish/),
  ).toBeVisible();
  await nav("Playground");
  await click("Predict");
  await expect(page.getByText("Predictions · 1")).toBeVisible();
  for (const method of ["SHAP", "LIME"]) {
    await click("Explain with " + method);
    await expect(
      page.getByRole("heading", {
        name: new RegExp(method + " · Prediction", "i"),
      }),
    ).toBeVisible({ timeout: 45000 });
  }
  await nav("Deployment");
  await click("Deploy model");
  await expect(page.getByRole("status")).toBeVisible();
  await click("Deactivate model");
  await expect(
    page.getByRole("button", { name: "Deploy model" }),
  ).toBeVisible();
  await nav("Forge Copilot");
  await click("Ask");
  await expect(page.locator('p[aria-live="polite"]')).toBeVisible();
});
