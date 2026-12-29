"use client";

import {
  ReactFlow,
  Background,
  MarkerType,
  Position,
  addEdge,
  useEdgesState,
  useNodesState,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useEffect } from "react";
import { RotateCcw, Unplug } from "lucide-react";

const steps = [
  "Dataset",
  "Select inputs",
  "Hold out test",
  "Clean & encode",
  "Scale",
  "Train & tune",
  "Evaluate",
];
const nodes: Node[] = steps.map((label, i) => ({
  id: String(i),
  data: { label },
  position: { x: (i < 4 ? i : 7 - i) * 180, y: i < 4 ? 0 : 130 },
  targetPosition:
    i === 4 ? Position.Top : i > 4 ? Position.Right : Position.Left,
  sourcePosition:
    i === 3 ? Position.Bottom : i > 3 ? Position.Left : Position.Right,
  type: i === 0 ? "input" : i === 6 ? "output" : "default",
  deletable: false,
}));
const connections: Edge[] = nodes.slice(1).map(({ id }, i) => ({
  id: "link-" + i,
  source: String(i),
  target: id,
}));

type Props = {
  stage: number;
  select: (stage: number) => void;
  validate: (ok: boolean) => void;
  target: string;
  mode: string;
  scale: string;
  setScale: (value: string) => void;
};

export default function Pipeline({
  stage,
  select,
  validate,
  target,
  mode,
  scale,
  setScale,
}: Props) {
  const [items, reset, onNodesChange] = useNodesState(nodes);
  const [links, setLinks, onEdgesChange] = useEdgesState(connections);
  const missing = connections.filter(
    (pair) =>
      !links.some(
        (edge) => edge.source === pair.source && edge.target === pair.target,
      ),
  );
  const valid = missing.length === 0;
  useEffect(() => validate(valid), [valid, validate]);
  const notes = [
    "Choose the outcome column and problem type.",
    "Exclude identifiers or fields that reveal the outcome.",
    "A held-out partition is reserved before preprocessing. The seed controls the split.",
    "Imputation and encoding fit independently inside each training fold.",
    "Scale numeric inputs inside each fold or select none to bypass this operation.",
    "Choose a mode and budget. Advanced mode enables explicit algorithms.",
    "Rank candidates by validation score. Only the selected winner sees the test set.",
  ];
  return (
    <div className="panel grid gap-3">
      <div className="flex flex-wrap gap-2 items-center">
        <strong className="grow">Visual pipeline</strong>
        <button
          type="button"
          disabled={!links.length}
          onClick={() => setLinks([])}
        >
          <Unplug size={16} />
          Disconnect all
        </button>
        <button
          type="button"
          onClick={() => {
            reset(nodes);
            setLinks(connections);
          }}
        >
          <RotateCcw size={16} />
          Restore layout & links
        </button>
      </div>
      <p>
        Drag blocks to arrange them. Select a block to edit its settings below.
        To reconnect steps, drag from an output dot to the next input.
      </p>
      <div
        className="overflow-hidden rounded-xl"
        style={{ height: 285, background: "var(--bg)" }}
      >
        <ReactFlow
          fitView
          fitViewOptions={{ padding: 0.12 }}
          minZoom={0.22}
          maxZoom={2}
          nodes={items.map((node, index) => ({
            ...node,
            style: {
              border:
                "1px solid " + (index === stage ? "#8074ff" : "var(--border)"),
              borderRadius: 12,
              color: "inherit",
              background: index === stage ? "#756aff38" : "var(--surface)",
            },
            data: {
              label: (
                <div>
                  <small>0{index + 1}</small>
                  <strong className="block text-sm">{steps[index]}</strong>
                  <div className="truncate">
                    {
                      [
                        target,
                        "Columns",
                        "Seeded split",
                        "Fold-safe",
                        scale,
                        mode,
                        "Test metrics",
                      ][index]
                    }
                  </div>
                </div>
              ),
            },
          }))}
          edges={links}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          defaultEdgeOptions={{
            type: "smoothstep",
            style: { stroke: "#827aff", strokeWidth: 2 },
            markerEnd: { type: MarkerType.ArrowClosed, color: "#827aff" },
          }}
          onNodeClick={(_, node) => select(Number(node.id))}
          isValidConnection={({ source, target }) =>
            connections.some(
              (pair) => pair.source === source && pair.target === target,
            )
          }
          onConnect={(edge) => setLinks((current) => addEdge(edge, current))}
        >
          <Background color="#7283a7" gap={20} />
        </ReactFlow>
      </div>
      {valid ? (
        <p>
          All stages connected. Split and evaluation order are locked to prevent
          leakage.
        </p>
      ) : (
        <div role="alert">
          <p>
            Connect all steps before training. Only consecutive stages may be
            linked.
          </p>
          <button
            type="button"
            onClick={() => setLinks((current) => addEdge(missing[0], current))}
          >
            Connect {steps[Number(missing[0].source)]} →{" "}
            {steps[Number(missing[0].target)]}
          </button>
        </div>
      )}
      <div className="fields">
        <label>
          Selected stage
          <select
            value={stage}
            onChange={(e) => select(Number(e.target.value))}
          >
            {steps.map((step, i) => (
              <option value={i} key={step}>
                {i + 1}. {step}
              </option>
            ))}
          </select>
        </label>
        {stage === 4 && (
          <label>
            Scaling strategy
            <select value={scale} onChange={(e) => setScale(e.target.value)}>
              {["standard", "robust", "minmax", "none"].map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      <p>{notes[stage]}</p>
    </div>
  );
}
