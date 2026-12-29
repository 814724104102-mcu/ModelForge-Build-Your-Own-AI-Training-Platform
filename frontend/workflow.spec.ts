import { test, expect } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
test.use({ launchOptions: { executablePath: process.env.CHROMIUM } });
test("private dataset round trip", async ({ page }) => {
  await page.goto(process.env.APP_URL || "http://127.0.0.1:3001");
  await page.getByLabel("Email").fill(randomUUID() + "@example.org");
  await page.getByLabel("Password").fill(randomUUID());
  await page.getByText("Create account", { exact: true }).click();
  await page.getByLabel("Project name").fill("Geometry");
  await page.getByText("Create new project").click();
  const path = "../sample_datasets/measurements.csv";
  await expect(page.locator("input[type=file]")).toBeEnabled();
  await page.locator("input[type=file]").setInputFiles(path);
  await page.getByText(/4 rows/).click();
  const download = page.waitForEvent("download");
  await page.getByText("Download original").click();
  expect(readFileSync(await (await download).path())).toEqual(
    readFileSync(path),
  );
  await page.getByText("Account & activity").click();
  await page.getByLabel("Display name").fill("Taylor");
  await page.getByText("Save profile").click();
  await expect(page.getByText("Taylor · Overview")).toBeVisible();
  await page.getByLabel("Key label").fill("Reader");
  await page.getByText("Issue read key").click();
  await expect(page.locator("code")).toHaveText(/^mf_/);
  await page.getByText("Revoke", { exact: true }).click();
  await expect(page.getByText(/Revoked read key/)).toBeVisible();
  await expect(page.getByRole("progressbar")).toHaveCount(0);
  await page.getByText("Sign out").click();
  await expect(page.getByLabel("Email")).toBeVisible();
});
