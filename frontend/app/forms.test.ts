import { test, expect } from "vitest";
import { configuration, parseBatch } from "./forms";

const schema = [
  { name: "price", type: "number" },
  { name: "city", type: "category" },
];
test("CSV preserves quoted fields, numeric conversion, missing values and column order", () => {
  expect(parseBatch('city,price\n"Chicago, IL",1.5\nParis,', schema)).toEqual([
    { price: 1.5, city: "Chicago, IL" },
    { price: null, city: "Paris" },
  ]);
});
test.each([
  "price,city\nNaN,Z",
  "price,city\nInfinity,Z",
  "price,city\n ,Z",
  "price,city,extra\n1,Z,y",
  "price,city\n",
  "price,zip\n2,Z",
])("rejects invalid input %s", (csv) => {
  expect(() => parseBatch(csv, schema)).toThrow();
});
test("enforces inference request row cap", () => {
  expect(() =>
    parseBatch("price,city\n" + "1,Y\n".repeat(1001), schema),
  ).toThrow(/rows/);
});
test("training form preserves multiple exclusions and algorithm selections", () => {
  const f = new FormData();
  for (const [key, value] of [
    ["target", "price"],
    ["exclude", "id"],
    ["exclude", "year"],
    ["algorithms", "tree"],
    ["algorithms", "forest"],
    ["balance", "on"],
    ["metric", "auto"],
    ["seed", "23"],
    ["trials", "2"],
  ])
    f.append(key, value);
  expect(configuration(f, "dataset")).toEqual({
    target: "price",
    version: "dataset",
    seed: 23,
    trials: 2,
    exclude: ["id", "year"],
    algorithms: ["tree", "forest"],
    balance: true,
  });
});
