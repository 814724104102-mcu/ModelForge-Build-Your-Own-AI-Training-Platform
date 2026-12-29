import { test, expect, type Page } from "@playwright/test";
import { randomUUID } from "node:crypto";

test.use({ launchOptions: { executablePath: process.env.CHROMIUM } });

const app = process.env.APP_URL || "http://127.0.0.1:3001";
const access = "Project access & shared models";
const empty = "No shared projects yet.";

async function createAccount(page: Page) {
  await page.goto(app);
  await page.getByLabel("Email").fill(randomUUID() + "@example.org");
  await page.getByLabel("Password").fill(randomUUID());
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByText(access)).toBeVisible({ timeout: 15000 });
}

async function loadSharedProjects(page: Page) {
  await page.reload();
  await page.getByText(access).click();
  await expect(
    page.getByRole("heading", { name: "Shared with you" }),
  ).toBeVisible();
}

test("an owner can grant, change and revoke project access across separate sessions", async ({
  browser,
  page: owner,
}) => {
  test.setTimeout(90000);
  const context = await browser.newContext();
  try {
    const member = await context.newPage();
    await createAccount(owner);
    await createAccount(member);
    await member.getByText(access).click();
    await expect(member.getByText(empty)).toBeVisible();
    const workspace = await member
      .getByText("Your workspace ID")
      .locator("code")
      .innerText();
    expect(workspace).toMatch(/^[\da-f-]{36}$/i);

    const project = "Access check " + randomUUID();
    await owner.getByLabel("Project name").fill(project);
    await owner.getByRole("button", { name: "Create new project" }).click();
    await expect(owner.getByLabel("Current project")).toContainText(project);
    await owner.getByText(access).click();
    await owner.getByLabel("Member workspace ID").fill(workspace);

    for (const role of ["viewer", "reviewer"]) {
      await owner.getByLabel("Member role").selectOption(role);
      await owner
        .getByRole("button", { name: "Grant or update access" })
        .click();
      await expect(owner.getByText(workspace + " · " + role)).toBeVisible();
      await loadSharedProjects(member);
      await expect(
        member.getByRole("heading", {
          name: project + " · " + role,
          exact: true,
        }),
      ).toBeVisible();
      await expect(member.getByLabel("Current project")).toHaveCount(0);
      await expect(member.getByLabel("Member workspace ID")).toHaveCount(0);
    }

    const revoke = owner.getByRole("button", { name: "Remove access" });
    await revoke.click();
    await expect(revoke).toHaveCount(0);
    await loadSharedProjects(member);
    await expect(member.getByText(empty)).toBeVisible();
    await expect(member.getByText(project, { exact: false })).toHaveCount(0);
  } finally {
    await context.close();
  }
});
