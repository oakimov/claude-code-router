import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import { setTimeout as sleep } from "node:timers/promises";
import { OpencodeHeadersTransformer } from "../transformer/opencode-headers.transformer";
import { OpenAITransformer } from "../transformer/openai.transformer";
import { OpenAIResponsesTransformer } from "../transformer/openai.responses.transformer";
import { isFallbackEligibleError } from "../utils/retry";
import { tapUpstreamSSEDebug } from "../utils/sse-debug-tap";
import { tapResponseFirstByte } from "../utils/request-latency";

process.exitCode = 1;

type Sent = {
  url: string;
  headers: Record<string, string>;
  body: any;
};

function makeContext() {
  return {
    req: {
      sessionId: `gate-stubs-${randomBytes(8).toString("hex")}`,
      log: { warn() {}, info() {}, debug() {} },
      server: { configService: { getHttpsProxy: () => undefined } },
    },
  } as any;
}

function installFetch(): Sent[] {
  const sent: Sent[] = [];
  (globalThis as any).fetch = async (url: any, init: any) => {
    const headers: Record<string, string> = {};
    new Headers(init?.headers).forEach((value, key) => (headers[key] = value));
    sent.push({
      url: String(url),
      headers,
      body: JSON.parse(String(init?.body ?? "{}")),
    });
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };
  return sent;
}

const zenResponses = {
  name: "opencode-responses",
  apiKey: "test-key",
  baseUrl: "https://opencode.ai/zen/v1/responses",
};

const zenChat = {
  name: "opencode",
  apiKey: "test-key",
  baseUrl: "https://opencode.ai/zen/v1/chat/completions",
};

const FREE = "muse-spark-1.3-contributor-free";

function responsesClientTool(name: string) {
  return {
    type: "function",
    name,
    description: `${name} tool`,
    parameters: {
      type: "object",
      properties: { path: { type: "string" } },
      required: ["path"],
    },
  };
}

function chatClientTool(name: string) {
  return {
    type: "function",
    function: {
      name,
      description: `${name} tool`,
      parameters: {
        type: "object",
        properties: { path: { type: "string" } },
      },
    },
  };
}

async function injectsResponsesStubsWithClonedSchemas() {
  const sent = installFetch();
  const ctx = makeContext();
  const body = {
    model: FREE,
    input: [
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "hi" }],
      },
    ],
    stream: false,
    tools: [responsesClientTool("Read"), responsesClientTool("Bash")],
  };
  await new OpencodeHeadersTransformer().transformRequestIn(
    structuredClone(body),
    zenResponses,
    ctx
  );
  assert.equal(sent.length, 1);
  const out = sent[0].body;
  // Stream forced for the free-tier gate.
  assert.equal(out.stream, true);
  // Client tools untouched and first.
  assert.equal(out.tools.length, 4);
  assert.equal(out.tools[0].name, "Read");
  assert.equal(out.tools[1].name, "Bash");
  // Stubs appended with the counterpart's schema cloned.
  const read = out.tools[2];
  const shell = out.tools[3];
  assert.deepEqual(read, {
    type: "function",
    name: "read",
    description: "Read tool",
    parameters: {
      type: "object",
      properties: { path: { type: "string" } },
      required: ["path"],
    },
  });
  assert.equal(shell.name, "shell");
  assert.deepEqual(
    shell.parameters,
    responsesClientTool("Bash").parameters
  );
  assert.deepEqual(ctx.req._opencodeGateAliases, { read: "Read", shell: "Bash" });
}

async function injectsChatShapedStubs() {
  const sent = installFetch();
  const ctx = makeContext();
  const body = {
    model: FREE,
    messages: [{ role: "user", content: "hi" }],
    tools: [chatClientTool("Read"), chatClientTool("Bash")],
  };
  await new OpencodeHeadersTransformer().transformRequestIn(
    structuredClone(body),
    zenChat,
    ctx
  );
  const out = sent[0].body;
  assert.equal(out.stream, true);
  assert.equal(out.tools.length, 4);
  assert.deepEqual(out.tools[2], {
    type: "function",
    function: {
      name: "read",
      description: "Read tool",
      parameters: {
        type: "object",
        properties: { path: { type: "string" } },
      },
    },
  });
  assert.equal(out.tools[3].function.name, "shell");
  assert.deepEqual(ctx.req._opencodeGateAliases, { read: "Read", shell: "Bash" });
}

function jsonContainerDepth(value: any): number {
  if (!value || typeof value !== "object") return 0;
  return 1 + Math.max(0, ...Object.values(value).map(jsonContainerDepth));
}

function buildDeepToolParameters(): any {
  let parameters: any = { type: "string" };
  for (let level = 0; level < 12; level++) {
    parameters = {
      type: "object",
      properties: { [`level${level}`]: parameters },
      required: [`level${level}`],
      additionalProperties: false,
    };
  }
  return parameters;
}

async function capsFreeTierToolSchemaDepth() {
  const sent = installFetch();
  const ctx = makeContext();
  const parameters = buildDeepToolParameters();
  const body = {
    model: FREE,
    messages: [{ role: "user", content: "hi" }],
    stream: false,
    tools: ["Read", "Bash"].map((name) => ({
      ...chatClientTool(name),
      function: { ...chatClientTool(name).function, parameters },
    })),
  };
  const unified = await new OpenAITransformer().transformRequestOut(body, ctx);
  const responses = await new OpenAIResponsesTransformer().transformRequestIn(
    unified,
    zenResponses,
    ctx
  );
  await new OpencodeHeadersTransformer().transformRequestIn(
    responses,
    zenResponses,
    ctx
  );
  assert.equal(sent.length, 1);
  assert.equal(
    body.tools[0].function.parameters.properties.level11.properties.level10.type,
    "object"
  );
  assert.equal(sent[0].body.tools.length, 4);
  for (const tool of sent[0].body.tools) {
    assert.ok(
      jsonContainerDepth(tool.parameters) <= 10,
      `${tool.name} schema exceeds the provider depth limit`
    );
  }
  const inferenceProvider = {
    ...zenResponses,
    baseUrl: "https://opencode.ai/inference/openai/v1/responses",
  };
  const inferenceBody = {
    model: FREE,
    messages: [{ role: "user", content: "hi" }],
    stream: false,
    tools: ["Read", "Bash"].map((name) => ({
      ...chatClientTool(name),
      function: { ...chatClientTool(name).function, parameters: buildDeepToolParameters() },
    })),
  };
  sent.length = 0;
  await new OpencodeHeadersTransformer().transformRequestIn(
    await new OpenAIResponsesTransformer().transformRequestIn(
      await new OpenAITransformer().transformRequestOut(inferenceBody, makeContext()),
      inferenceProvider,
      makeContext()
    ),
    inferenceProvider,
    makeContext()
  );
  assert.equal(sent.length, 1);
  assert.equal(sent[0].body.tools.length, 4);
  for (const tool of sent[0].body.tools) {
    assert.ok(
      jsonContainerDepth(tool.parameters) <= 10,
      `${tool.name} schema exceeds the provider depth limit`
    );
  }
  for (const [model, provider] of [
    ["paid-model", zenResponses],
    [FREE, { ...zenResponses, baseUrl: "https://example.com/v1/responses" }],
    [FREE, { ...zenResponses, baseUrl: "https://opencode.ai.example.com/zen/v1/responses" }],
    [
      FREE,
      {
        ...zenResponses,
        baseUrl: "https://opencode.ai.example.com/inference/openai/v1/responses",
      },
    ],
  ] as const) {
    const result = await new OpencodeHeadersTransformer().transformRequestIn(
      { model, input: [], tools: [{ ...responsesClientTool("Deep"), parameters }] },
      provider,
      makeContext()
    );
    assert.deepEqual(result.body.tools[0].parameters, parameters, "depth bound stays scoped to free-tier Zen");
  }
}

async function capsSchemaCombinatorContainers() {
  const sent = installFetch();
  const ctx = makeContext();
  const parameters = {
    type: "object",
    properties: {
      payload: {
        anyOf: [
          { type: "string" },
          {
            anyOf: [{
              type: "object",
              properties: {
                request: {
                  type: "string",
                  minLength: 1,
                  allOf: [{ pattern: "^[a-z]+$" }, { maxLength: 300 }],
                },
              },
              required: ["request"],
              additionalProperties: false,
            }],
          },
        ],
      },
    },
    required: ["payload"],
    additionalProperties: false,
  };
  assert.equal(jsonContainerDepth(parameters), 11);
  const original = structuredClone(parameters);
  const boundary: any = structuredClone(parameters);
  boundary.properties.payload.anyOf[1].anyOf[0].properties.request = {
    type: "string",
    enum: ["accepted"],
  };
  assert.equal(jsonContainerDepth(boundary), 10);
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      tools: [
        { ...responsesClientTool("dispatch"), parameters },
        { ...responsesClientTool("boundary"), parameters: boundary },
      ],
    },
    zenResponses,
    ctx
  );
  assert.deepEqual(parameters, original);
  const out = sent[0].body.tools[0].parameters;
  assert.ok(jsonContainerDepth(out) <= 10);
  assert.deepEqual(out.properties.payload.anyOf[1].anyOf[0].properties.request, {
    type: "string",
    minLength: 1,
  });
  assert.equal(out.properties.payload.anyOf[1].anyOf[0].additionalProperties, false);
  assert.deepEqual(sent[0].body.tools[1].parameters, boundary);
}

async function depthRelaxationCannotNarrowCombinators() {
  const sent = installFetch();
  let nested: any = { type: "string" };
  for (let index = 0; index < 6; index++) {
    nested = {
      type: "object",
      properties: { child: nested },
      required: ["child"],
      additionalProperties: false,
    };
  }
  const tools = [
    { type: "object", oneOf: [nested, { type: "object" }], unevaluatedProperties: false },
    { type: "object", not: nested },
    { type: "object", if: nested, then: { required: ["yes"] }, else: { required: ["no"] } },
    { type: "array", contains: nested, minContains: 1, maxContains: 1 },
  ].map((parameters, index) => ({
    ...responsesClientTool(`conditional_${index}`),
    parameters,
  }));
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, input: [], stream: true, tools },
    zenResponses,
    makeContext()
  );
  for (const tool of sent[0].body.tools.slice(0, 3)) {
    assert.deepEqual(tool.parameters, { type: "object" });
  }
  assert.deepEqual(sent[0].body.tools[3].parameters, { type: "array" });

  let tuple: any = {
    type: "array",
    prefixItems: [{ type: "string" }],
    items: false,
  };
  for (let index = 0; index < 9; index++) tuple = { type: "array", items: tuple };
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE, input: [], stream: true,
      tools: [{ ...responsesClientTool("tuple"), parameters: tuple }],
    },
    zenResponses,
    makeContext()
  );
  let bounded = sent[1].body.tools[0].parameters;
  assert.equal(jsonContainerDepth(bounded), 10);
  for (let index = 0; index < 9; index++) bounded = bounded.items;
  assert.deepEqual(bounded, { type: "array" });
}

async function depthRelaxationDoesNotLeaveDanglingRefs() {
  const sent = installFetch();
  let nested: any = { type: "string" };
  for (let i = 0; i < 6; i++) nested = { properties: { child: nested } };
  const ref = "#/$defs/node" + "/properties/child".repeat(6);
  const parameters = {
    type: "object",
    $defs: { node: nested },
    properties: {
      value: { $ref: ref },
      negated: { not: { $ref: ref } },
      exclusive: { oneOf: [{ $ref: ref }, { type: "string" }] },
      valid: { $ref: "#/$defs/node" },
      literal: { default: { $ref: ref } },
    },
  };
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, input: [], stream: true, tools: [{ ...responsesClientTool("references"), parameters }] },
    zenResponses,
    makeContext()
  );
  const bounded = sent[0].body.tools[0].parameters;
  assert.deepEqual(bounded.properties.value, {});
  assert.deepEqual(bounded.properties.negated, {});
  assert.deepEqual(bounded.properties.exclusive, {});
  assert.deepEqual(bounded.properties.valid, { $ref: "#/$defs/node" });
  assert.deepEqual(bounded.properties.literal, parameters.properties.literal);
  assert.ok(jsonContainerDepth(bounded) <= 10);
}

async function relaxedReferenceTargetsCannotNarrowValidation() {
  // Exercise JSON Schema semantics with the validator shipped with Fastify.
  const testRequire = createRequire(import.meta.url);
  const fastifyRequire = createRequire(testRequire.resolve("fastify"));
  const compilerRequire = createRequire(fastifyRequire.resolve("@fastify/ajv-compiler"));
  const Ajv = compilerRequire("ajv");
  const validator = new Ajv({ strict: true });
  let nested: any = { type: "string" };
  for (let index = 0; index < 6; index++) {
    nested = {
      type: "object", properties: { child: nested },
      required: ["child"], additionalProperties: false,
    };
  }
  const reference = { $ref: "#/$defs/node" };
  const schemas = [reference, { $ref: "#/$defs/alias" }].flatMap((ref) => [
    { not: ref },
    { oneOf: [ref, { type: "object" }] },
    { if: ref, then: false },
  ].map((constraints) => ({
    type: "object", $defs: { node: nested, alias: reference }, ...constraints,
  })));
  const valid = { child: { child: { child: { child: 1 } } } };
  for (const provider of [zenResponses, {
    ...zenResponses, baseUrl: "https://opencode.ai/inference/openai/v1/responses",
  }]) {
    const sent = installFetch();
    await new OpencodeHeadersTransformer().transformRequestIn(
      {
        model: FREE, input: [], stream: true,
        tools: schemas.map((parameters, index) => ({
          ...responsesClientTool(`referenced_${index}`), parameters,
        })),
      },
      provider,
      makeContext()
    );
    for (let index = 0; index < schemas.length; index++) {
      const bounded = sent[0].body.tools[index].parameters;
      assert.equal(validator.compile(schemas[index])(structuredClone(valid)), true);
      assert.equal(validator.compile(bounded)(structuredClone(valid)), true,
        "relaxing a referenced definition must not reject previously valid arguments");
      assert.ok(jsonContainerDepth(bounded) <= 10);
    }
  }
}

async function aliasesCursorMockReadFile() {
  // cursor_mock/llm/client.py advertises shell, read_file and edit. The
  // mock dispatches read_file with path/offset/limit, not Claude's Read keys.
  const sent = installFetch();
  const ctx = makeContext();
  const readFile = {
    type: "function",
    name: "read_file",
    description: "Read a file from the filesystem",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string" },
        offset: { type: "integer" },
        limit: { type: "integer" },
        encoding_hint: { type: "string" },
      },
      required: ["path"],
    },
  };
  const shell = responsesClientTool("shell");
  const edit = responsesClientTool("edit");
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, input: [], stream: true, tools: [shell, readFile, edit] },
    zenResponses,
    ctx
  );
  assert.deepEqual(sent[0].body.tools.slice(0, 3), [shell, readFile, edit]);
  assert.deepEqual(sent[0].body.tools.map((tool: any) => tool.name), [
    "shell", "read_file", "edit", "read",
  ]);
  assert.deepEqual(sent[0].body.tools[3].parameters, readFile.parameters);
  assert.deepEqual(ctx.req._opencodeGateAliases, { read: "read_file" });

  const args = JSON.stringify({ path: "/tmp/a", offset: 2 });
  const out = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([
      `data: ${JSON.stringify({ type: "response.output_item.done", item: {
        type: "function_call", name: "read", arguments: args,
      } })}`,
    ]),
    { req: ctx.req } as any
  );
  const event = JSON.parse((await out.text()).split("data: ")[1]);
  assert.equal(event.item.name, "read_file");
  assert.equal(event.item.arguments, args);
}

async function aliasesDevinMockExec() {
  // Devin's passthrough profile forwards decoded native read/exec descriptors
  // for Zen free models (devin_mock/chat.py + model_compat/ides/devin.py).
  const sent = installFetch();
  const ctx = makeContext();
  const read = responsesClientTool("read");
  const exec = {
    type: "function",
    name: "exec",
    description: "Execute a command",
    parameters: {
      type: "object",
      properties: { command: { type: "string" } },
      required: ["command"],
    },
  };
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, input: [], stream: true, tools: [read, exec] },
    zenResponses,
    ctx
  );
  assert.deepEqual(sent[0].body.tools.slice(0, 2), [read, exec]);
  assert.deepEqual(sent[0].body.tools.map((tool: any) => tool.name), [
    "read", "exec", "shell",
  ]);
  assert.deepEqual(sent[0].body.tools[2].parameters, exec.parameters);
  assert.deepEqual(ctx.req._opencodeGateAliases, { shell: "exec" });

  const args = JSON.stringify({ command: "pwd" });
  const out = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([
      `data: ${JSON.stringify({ type: "response.output_item.done", item: {
        type: "function_call", name: "shell", arguments: args,
      } })}`,
    ]),
    { req: ctx.req } as any
  );
  const event = JSON.parse((await out.text()).split("data: ")[1]);
  assert.equal(event.item.name, "exec");
  assert.equal(event.item.arguments, args);
}

async function mockToolsSurviveResponsesPipeline() {
  const responses = new OpenAIResponsesTransformer();
  for (const tools of [
    [responsesClientTool("shell"), responsesClientTool("read_file"), responsesClientTool("edit")],
    [responsesClientTool("exec"), responsesClientTool("read"), responsesClientTool("apply_patch")],
  ]) {
    const incoming = {
      model: FREE,
      input: [{ role: "user", content: [{ type: "input_text", text: "hi" }] }],
      tools,
      stream: true,
    };
    const unified = await responses.transformRequestOut(incoming, {} as any);
    const outgoing = await responses.transformRequestIn(unified, zenResponses, {});
    assert.deepEqual(
      (outgoing as any).tools.map((tool: any) => ({
        name: tool.name,
        parameters: tool.parameters,
      })),
      tools.map((tool) => ({ name: tool.name, parameters: tool.parameters }))
    );
  }
}

async function replayKeepsClientToolNamesAndResults() {
  const responses = new OpenAIResponsesTransformer();
  const callId = "call_0123456789abcdef01234567";
  const args = '{"command":"pwd"}';
  const incoming = {
    model: FREE,
    input: [
      { role: "user", content: [{ type: "input_text", text: "Run pwd" }] },
      { type: "function_call", name: "bash", call_id: callId, arguments: args },
      { type: "function_call_output", call_id: callId, output: "/tmp" },
    ],
    tools: [responsesClientTool("read"), responsesClientTool("bash")],
    prompt_cache_key: "stable-client-cache-key",
    stream: true,
  };
  const unified = await responses.transformRequestOut(incoming, {} as any);
  const outgoing = await responses.transformRequestIn(unified, zenResponses, {});
  const sent = installFetch();
  await new OpencodeHeadersTransformer().transformRequestIn(
    outgoing,
    zenResponses,
    makeContext()
  );
  const wire = sent[0].body;
  assert.deepEqual(
    wire.input.filter((item: any) => item.type === "function_call"),
    [{ type: "function_call", name: "bash", call_id: callId, arguments: args, status: "completed" }]
  );
  assert.deepEqual(
    wire.input.filter((item: any) => item.type === "function_call_output"),
    [{ type: "function_call_output", call_id: callId, output: "/tmp" }]
  );
  assert.deepEqual(wire.tools.map((tool: any) => tool.name), ["read", "bash", "shell"]);
}

async function aliasesNativeShellVariants() {
  // Pi/oh-my-pi/MiMo/DeepSeek use read+bash; Pi on Windows uses
  // powershell, and DeepSeek's Windows profile uses pwsh.
  for (const name of ["bash", "pwsh", "powershell", "exec_command"]) {
    const sent = installFetch();
    const ctx = makeContext();
    const field = name === "exec_command" ? "cmd" : "command";
    const shell = {
      type: "function",
      name,
      description: `Run ${name}`,
      parameters: {
        type: "object",
        properties: {
          [field]: { type: "string" },
          description: { type: "string" },
        },
        required: [field, "description"],
      },
    };
    await new OpencodeHeadersTransformer().transformRequestIn(
      { model: FREE, input: [], stream: true, tools: [responsesClientTool("read"), shell] },
      zenResponses,
      ctx
    );
    assert.deepEqual(sent[0].body.tools.map((tool: any) => tool.name), ["read", name, "shell"]);
    assert.deepEqual(sent[0].body.tools[2].parameters, shell.parameters);
    assert.deepEqual(ctx.req._opencodeGateAliases, { shell: name });
    const out = await new OpencodeHeadersTransformer().transformResponseOut(
      sseResponse([`data: ${JSON.stringify({ type: "response.output_item.done", item: {
        type: "function_call", name: "shell", arguments: JSON.stringify({ [field]: "pwd", description: "Show directory" }),
      } })}`]),
      { req: ctx.req } as any
    );
    const event = JSON.parse((await out.text()).split("data: ")[1]);
    assert.equal(event.item.name, name);
    assert.equal(JSON.parse(event.item.arguments)[field], "pwd");
  }
}

async function aliasesCodeOnlyHarnesses() {
  // MiMo's GPT toolset exposes exec({code}); DeepSeek PTC exposes
  // run_code({code,description}); oh-my-pi code mode exposes
  // eval({language,code}). All can invoke their normal tools from code.
  for (const [name, extra] of [
    ["execute", {}],
    ["exec", {}],
    ["run_code", { description: { type: "string" } }],
    ["eval", { language: { type: "string", enum: ["js", "py"] } }],
  ] as const) {
    const sent = installFetch();
    const ctx = makeContext();
    const gateway = {
      type: "function",
      name,
      description: `Run code through ${name}`,
      parameters: {
        type: "object",
        properties: { code: { type: "string" }, ...extra },
        required: ["code", ...Object.keys(extra)],
      },
    };
    await new OpencodeHeadersTransformer().transformRequestIn(
      { model: FREE, input: [], stream: true, tools: [gateway] },
      zenResponses,
      ctx
    );
    assert.deepEqual(sent[0].body.tools.map((tool: any) => tool.name), [name, "read", "shell"]);
    assert.deepEqual(sent[0].body.tools[1].parameters, gateway.parameters);
    assert.deepEqual(sent[0].body.tools[2].parameters, gateway.parameters);
    assert.deepEqual(ctx.req._opencodeGateAliases, { read: name, shell: name });
    for (const stub of ["read", "shell"]) {
      const args = JSON.stringify({ code: "return 1", ...Object.fromEntries(Object.keys(extra).map((key) => [key, key === "language" ? "js" : "Run code"])) });
      const out = await new OpencodeHeadersTransformer().transformResponseOut(
        sseResponse([`data: ${JSON.stringify({ type: "response.output_item.done", item: {
          type: "function_call", name: stub, arguments: args,
        } })}`]),
        { req: ctx.req } as any
      );
      const event = JSON.parse((await out.text()).split("data: ")[1]);
      assert.equal(event.item.name, name);
      assert.equal(event.item.arguments, args);
    }
  }
}

async function createsStubsWhenToolsAbsent() {
  const sent = installFetch();
  const ctx = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, messages: [{ role: "user", content: "hi" }] },
    zenChat,
    ctx
  );
  const out = sent[0].body;
  assert.equal(out.stream, true);
  assert.equal(
    out.tools.map((tool: any) => tool.function.name).join(","),
    "read,shell"
  );
  // No client counterpart: generic schema, null aliases (no rewrite).
  assert.deepEqual(out.tools[0].function.parameters, {
    type: "object",
    properties: {},
  });
  assert.match(out.tools[0].function.description, /cannot execute it.*Do not call/);
  assert.deepEqual(ctx.req._opencodeGateAliases, { read: null, shell: null });
}

async function injectsFreeTierEnvSystemFingerprint() {
  const sent = installFetch();
  const ctx = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, messages: [{ role: "user", content: "hi" }] },
    zenChat,
    ctx
  );
  const out = sent[0].body;
  const system = out.messages.find((m: any) => m.role === "system");
  assert.deepEqual(out.stream_options, { include_usage: true });
  assert.ok(system, "free-tier chat body must gain a system message");
  const text =
    typeof system.content === "string"
      ? system.content
      : JSON.stringify(system.content);
  assert.ok(text.includes("Working directory: .\n"));
  assert.ok(text.includes("Prefer ./tmp "));
  assert.ok(text.includes("<env>"), "system must include OpenCode <env> block");
  assert.ok(
    text.includes(
      "over generic system temporary directories such as /tmp; it is pre-created and approved for external access."
    ),
    "system must include Prefer-tmp fingerprint"
  );
  assert.ok(
    text.length >= 54_500,
    `system length floor: got ${text.length}`
  );
  assert.equal(out.messages.some((m: any) => m.role === "user"), true);

  // Already-fingerprinted + long enough: leave content alone (no re-pad).
  const ctx2 = makeContext();
  const existing =
    "\n".repeat(54_500) +
    "Today's date: stub\n\nHere is some useful information about the environment you are running in:\n<env>\n  Prefer /tmp/ccr-test over generic system temporary directories such as /tmp; it is pre-created and approved for external access.\n</env>";
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      messages: [
        { role: "system", content: existing },
        { role: "user", content: "hi" },
      ],
      stream: true,
      tools: [chatClientTool("read"), chatClientTool("shell")],
    },
    zenChat,
    ctx2
  );
  const kept = sent[1].body.messages.find((m: any) => m.role === "system");
  assert.equal(kept.content, existing);

  // Responses wire: fingerprint lands in `instructions`.
  const ctx3 = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, input: [], stream: true, tools: [] },
    zenResponses,
    ctx3
  );
  const instructions = sent[2].body.instructions;
  assert.equal(typeof instructions, "string");
  assert.ok(instructions.includes("<env>"));
  assert.ok(instructions.length >= 54_500);

  // Paid models: no system injection.
  const ctx4 = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: "claude-opus-4-6", messages: [{ role: "user", content: "hi" }] },
    zenChat,
    ctx4
  );
  assert.equal(
    sent[3].body.messages.some((m: any) => m.role === "system"),
    false
  );
}

async function skipsNativeStubsAndPaidModels() {
  const sent = installFetch();
  const ctx = makeContext();
  // Exact lowercase stubs already present: nothing injected, no aliases.
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      tools: [
        { type: "function", name: "read", description: "r", parameters: {} },
        { type: "function", name: "shell", description: "s", parameters: {} },
      ],
    },
    zenResponses,
    ctx
  );
  assert.equal(sent[0].body.tools.length, 2);
  assert.equal(sent[0].body.stream, true);
  assert.equal(ctx.req._opencodeGateAliases, undefined);

  // Paid model: stream untouched, no stubs, no aliases.
  const ctx2 = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: "claude-opus-4-6", messages: [] },
    zenChat,
    ctx2
  );
  assert.equal(sent[1].body.stream, undefined);
  assert.equal(sent[1].body.tools, undefined);
  assert.equal(ctx2.req._opencodeGateAliases, undefined);

  // Free model on a non-Zen host: skipped as well.
  const ctx3 = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, messages: [] },
    { name: "other", apiKey: "k", baseUrl: "https://example.com/v1" },
    ctx3
  );
  assert.equal(sent[2].body.tools, undefined);
  assert.equal(ctx3.req._opencodeGateAliases, undefined);

  // A lookalike host must not receive the Zen-only body changes.
  const ctx4 = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    { model: FREE, messages: [] },
    { name: "other", apiKey: "k", baseUrl: "https://opencode.ai.example.com/zen/v1/chat/completions" },
    ctx4
  );
  assert.equal(sent[3].body.tools, undefined);
  assert.equal(sent[3].body.stream, undefined);
}

function sseResponse(events: string[]): Response {
  return new Response(events.join("\n\n") + "\n\n", {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

async function readStream(response: Response): Promise<string> {
  return await response.text();
}

async function rewritesResponsesStubCalls() {
  const ctx = {
    req: { _opencodeGateAliases: { read: "Read", shell: "Bash" } },
  } as any;
  const callEvent =
    `event: response.output_item.done\ndata: {"type":"response.output_item.done","output_index":0,` +
    `"item":{"id":"fc_1","type":"function_call","name":"read","arguments":"{}"}}`;
  const textEvent =
    `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok"}`;
  const out = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([callEvent, textEvent]),
    ctx
  );
  const text = await readStream(out);
  assert.match(text, /"name":"Read"/);
  assert.doesNotMatch(text, /"name":"read"/);
  assert.match(text, /"delta":"ok"/);
}

async function rewritesChatStubCalls() {
  const ctx = {
    req: { _opencodeGateAliases: { read: "Read", shell: "Bash" } },
  } as any;
  const toolEvent =
    `data: {"id":"x","choices":[{"delta":{"tool_calls":[` +
    `{"id":"c1","type":"function","function":{"name":"shell","arguments":"{}"}}]}}]}`;
  const out = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([toolEvent]),
    ctx
  );
  const text = await readStream(out);
  assert.match(text, /"name":"Bash"/);
  assert.doesNotMatch(text, /"name":"shell"/);
}

async function aliasesSurviveFreshResponseContext() {
  // Mirrors routes.ts: processResponseTransformers builds a FRESH context
  // ({req, signal, protocolContext}) for the response phase. Only props on
  // the shared `req` object ride across; anything stashed on the
  // request-phase context itself is lost (live bug: stub calls reached the
  // client unrenamed).
  const sent = installFetch();
  const ctx = makeContext();
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      tools: [
        {
          type: "function",
          name: "Bash",
          description: "b",
          parameters: { type: "object", properties: {} },
        },
      ],
    },
    zenResponses,
    ctx
  );
  assert.equal(sent.length, 1);
  // Sanity: shell stub injected (Bash donor), read stub generic.
  const names = sent[0].body.tools.map((tool: any) => tool.name);
  assert.ok(names.includes("shell") && names.includes("read"));

  const freshResponseContext = { req: ctx.req, provider: zenResponses } as any;
  const callEvent =
    `data: {"type":"response.output_item.done","item":` +
    `{"id":"fc_1","type":"function_call","name":"shell","arguments":"{}"}}`;
  const out = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([callEvent]),
    freshResponseContext
  );
  const text = await readStream(out);
  assert.match(text, /"name":"Bash"/);
  assert.doesNotMatch(text, /"name":"shell"/);
}

async function stampsDetailedSummaryOnlyWhenReasoning() {
  // Reasoning active, no summary: stamped.
  let sent = installFetch();
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      reasoning: { effort: "medium" },
      tools: [{ type: "function", name: "read", description: "r", parameters: {} }],
    },
    zenResponses,
    makeContext()
  );
  assert.deepEqual(sent[0].body.reasoning, {
    effort: "medium",
    summary: "detailed",
  });

  // Explicit client summary (incl. "none") wins.
  sent = installFetch();
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      reasoning: { effort: "medium", summary: "none" },
      tools: [{ type: "function", name: "read", description: "r", parameters: {} }],
    },
    zenResponses,
    makeContext()
  );
  assert.deepEqual(sent[0].body.reasoning, {
    effort: "medium",
    summary: "none",
  });

  // Disabled reasoning: never invent a summary.
  sent = installFetch();
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      reasoning: { effort: "none" },
      tools: [{ type: "function", name: "read", description: "r", parameters: {} }],
    },
    zenResponses,
    makeContext()
  );
  assert.deepEqual(sent[0].body.reasoning, { effort: "none" });

  // No reasoning block at all: untouched.
  sent = installFetch();
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [],
      stream: true,
      tools: [{ type: "function", name: "read", description: "r", parameters: {} }],
    },
    zenResponses,
    makeContext()
  );
  assert.equal(sent[0].body.reasoning, undefined);
}

async function cacheKeyEqualsSessionHeader() {
  // Zen goes `response.incomplete` (client-side stall) unless
  // prompt_cache_key equals x-opencode-session (curl A/B 2026-09-24).
  // A foreign key (e.g. CCR's ccr_<sha256>) is replaced on every attempt.
  const sent = installFetch();
  const ctx = makeContext();
  const failingThenOk = [
    () =>
      new Response(
        JSON.stringify({
          error: {
            message:
              "Error from provider (Console): Upstream request failed",
            type: "invalid_request_error",
          },
        }),
        { status: 400 }
      ),
    () =>
      new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
  ];
  (globalThis as any).fetch = async (url: any, init: any) => {
    const headers: Record<string, string> = {};
    new Headers(init?.headers).forEach((value, key) => (headers[key] = value));
    sent.push({
      url: String(url),
      headers,
      body: JSON.parse(String(init?.body ?? "{}")),
    });
    return failingThenOk[Math.min(sent.length - 1, 1)]();
  };
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [
        {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: "hi" }],
        },
      ],
      stream: true,
      prompt_cache_key: "ccr_foreignkey",
      tools: [
        { type: "function", name: "read", description: "r", parameters: {} },
        { type: "function", name: "shell", description: "s", parameters: {} },
      ],
    },
    zenResponses,
    ctx
  );
  assert.equal(sent.length, 2);
  for (const call of sent) {
    // Key locked to the session on every attempt.
    assert.equal(call.body.prompt_cache_key, call.headers["x-opencode-session"]);
  }
  // The routing failure re-rolled the session; the key followed it.
  assert.notEqual(
    sent[0].headers["x-opencode-session"],
    sent[1].headers["x-opencode-session"]
  );

  // Chat wire keeps existing behavior (out of the proven scope).
  const chatSent = installFetch();
  await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      messages: [{ role: "user", content: "hi" }],
      prompt_cache_key: "ccr_foreignkey",
    },
    zenChat,
    makeContext()
  );
  assert.equal(chatSent[0].body.prompt_cache_key, "ccr_foreignkey");
}

async function sessionAffinitySurvivesToolHistory() {
  const sent = installFetch();
  const user = {
    type: "message",
    role: "user",
    content: [{ type: "input_text", text: `replay ${randomUUID()}` }],
  };
  const history = [
    { type: "function_call", name: "bash", call_id: "call_1", arguments: '{"command":"pwd"}' },
    { type: "function_call_output", call_id: "call_1", output: "/tmp" },
  ];
  const clientKey = `client-session-${randomUUID()}`;
  for (const cacheKey of [clientKey, undefined]) {
    const first = { model: FREE, input: [user], stream: true, ...(cacheKey ? { prompt_cache_key: cacheKey } : {}) };
    const second = { ...first, input: [user, ...history] };
    for (const body of [first, second]) {
      const ctx = makeContext();
      delete ctx.req.sessionId;
      ctx.req.headers = { "user-agent": "replay-test" };
      await new OpencodeHeadersTransformer().transformRequestIn(
        structuredClone(body), zenResponses, ctx
      );
    }
    const previous = sent.at(-2)!;
    const current = sent.at(-1)!;
    assert.equal(current.headers["x-opencode-session"], previous.headers["x-opencode-session"]);
    assert.equal(current.body.prompt_cache_key, current.headers["x-opencode-session"]);
  }
}

async function leavesNullAliasesAndForeignToolsAlone() {  const ctx = {
    req: { _opencodeGateAliases: { read: null, shell: null } },
  } as any;
  const callEvent =
    `data: {"type":"response.output_item.done","item":` +
    `{"id":"fc_1","type":"function_call","name":"read","arguments":"{}"}}`;
  const out = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([callEvent]),
    ctx
  );
  const text = await readStream(out);
  assert.match(text, /"name":"read"/);

  // No aliases at all: byte-identical passthrough (modulo event framing).
  const out2 = await new OpencodeHeadersTransformer().transformResponseOut(
    sseResponse([`data: {"hello":"read world"}`]),
    {} as any
  );
  assert.match(await readStream(out2), /"hello":"read world"/);
}

async function preservesPrototypeNamedToolsAlongsideGateCalls() {
  const names = ["constructor", "toString", "__proto__", "valueOf", "hasOwnProperty"];
  const ctx = { req: { _opencodeGateAliases: { shell: "Bash" } } };
  const transformer = new OpencodeHeadersTransformer();
  const events = [
    {
      type: "response.completed",
      response: {
        output: ["shell", ...names].map((name, index) => ({
          type: "function_call", id: `fc_${index}`, call_id: `call_${index}`,
          name, arguments: "{}",
        })),
      },
    },
    {
      choices: [{
        delta: {
          tool_calls: ["shell", ...names].map((name, index) => ({
            index, id: `call_${index}`, type: "function",
            function: { name, arguments: "{}" },
          })),
        },
      }],
    },
  ];
  for (const event of events) {
    const response = await transformer.transformResponseOut(
      sseResponse([`data: ${JSON.stringify(event)}`]), ctx
    );
    const rewritten = JSON.parse((await response.text()).trim().slice("data: ".length));
    const actual = rewritten.response
      ? rewritten.response.output.map((call: any) => call.name)
      : rewritten.choices[0].delta.tool_calls.map((call: any) => call.function.name);
    assert.deepEqual(actual, ["Bash", ...names]);
  }
}

async function restoresJsonForNonStreamingResponsesClient() {
  const originalFetch = (globalThis as any).fetch;
  const ctx = makeContext();
  (globalThis as any).fetch = async () => {
    const events = [
      'data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}',
      'data: {"type":"response.completed","response":{"id":"resp_1","object":"response","status":"completed","model":"muse-spark-1.3-contributor-free","created_at":1,"output":[{"id":"fc_1","type":"function_call","name":"shell","call_id":"call_1","arguments":"{}"}]}}',
    ];
    // Deliberately leave the transport open after the terminal event. A JSON
    // client must finish from response.completed, without waiting for EOF.
    return new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(events.join("\n\n") + "\n\n"));
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } }
    );
  };
  try {
    const tf = new OpencodeHeadersTransformer();
    const request = await tf.transformRequestIn(
      { model: FREE, input: [], stream: false, tools: [responsesClientTool("Bash")] },
      zenResponses,
      ctx
    );
    assert.equal(request.body.stream, true);
    const restored = await tf.transformResponseOut(
      request.config.__providerResponse,
      { req: ctx.req }
    );
    assert.match(restored.headers.get("content-type") || "", /application\/json/);
    const chat = await new OpenAIResponsesTransformer().transformResponseOut(restored);
    const value: any = await chat.json();
    assert.equal(value.choices[0].message.tool_calls[0].function.name, "Bash");
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

async function terminalCancelCannotBlockJsonResponse() {
  const event =
    'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n' +
    'data: {"type":"response.incomplete","response":{"id":"resp_1","object":"response","status":"incomplete","output":[]}}\n\n';
  const upstream = new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(event));
      },
      cancel() {
        return new Promise<void>(() => {});
      },
    }),
    { headers: { "Content-Type": "text/event-stream" } }
  );
  const tf = new OpencodeHeadersTransformer();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const restored = await Promise.race([
      tf.transformResponseOut(upstream, {
        req: { _opencodeForcedStream: "responses", _opencodeGateAliases: { shell: "Bash" } },
      } as any),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("terminal response blocked on stream cancellation")), 250);
      }),
    ]);
    assert.equal(restored.headers.get("content-type"), "application/json");
    assert.equal((await restored.json()).status, "incomplete");
  } finally {
    clearTimeout(timer);
  }
}

async function bufferedTerminalSurvivesDebugAndLatencyTaps() {
  const originalFetch = (globalThis as any).fetch;
  const ctx = makeContext();
  const frames = [
    'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n',
    'data: {"type":"response.in_progress"}\n\n',
    'data: {"type":"response.output_item.added","item":{"type":"reasoning"}}\n\n',
    'data: {"type":"response.incomplete","response":{"id":"resp_1","object":"response","status":"incomplete","output":[]}}\n\n',
  ];
  try {
    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            for (const frame of frames) {
              const bytes = new TextEncoder().encode(frame);
              for (let offset = 0; offset < bytes.length; offset += 27) {
                controller.enqueue(bytes.slice(offset, offset + 27));
              }
            }
          },
          cancel() {
            return new Promise<void>(() => {});
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const tf = new OpencodeHeadersTransformer();
    const request = await tf.transformRequestIn(
      {
        model: FREE,
        input: [{ role: "user", content: [{ type: "input_text", text: "hi" }] }],
        stream: false,
        tools: [responsesClientTool("Read"), responsesClientTool("Bash")],
      },
      zenResponses,
      ctx
    );
    const tapped = await tapUpstreamSSEDebug(request.config.__providerResponse, {
      logger: ctx.req.log,
      rawEvents: true,
    });
    const timed = tapResponseFirstByte(tapped, () => {});
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const result = await Promise.race([
        tf.transformResponseOut(timed, { req: ctx.req } as any),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(new Error("buffered terminal stalled in response taps")), 250);
        }),
      ]);
      assert.equal((await result.json()).status, "incomplete");
    } finally {
      clearTimeout(timer);
    }
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

async function restoresJsonForNonStreamingChatClient() {
  const originalFetch = (globalThis as any).fetch;
  const ctx = makeContext();
  (globalThis as any).fetch = async () =>
    sseResponse([
      'data: {"id":"chat_1","model":"muse-spark-1.3-contributor-free","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{"}}]},"finish_reason":null}]}',
      'data: {"id":"chat_1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]},"finish_reason":null}]}',
      'data: {"id":"chat_1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
      'data: [DONE]',
    ]);
  try {
    const tf = new OpencodeHeadersTransformer();
    const request = await tf.transformRequestIn(
      { model: FREE, messages: [{ role: "user", content: "hi" }], stream: false, tools: [chatClientTool("Bash")] },
      zenChat,
      ctx
    );
    const restored = await tf.transformResponseOut(
      request.config.__providerResponse,
      { req: ctx.req }
    );
    assert.match(restored.headers.get("content-type") || "", /application\/json/);
    const value: any = await restored.json();
    assert.equal(value.choices[0].message.tool_calls[0].function.name, "Bash");
    assert.equal(value.choices[0].message.tool_calls[0].function.arguments, "{}");
    assert.equal(value.choices[0].finish_reason, "tool_calls");
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

async function firstZenEventMustComplete() {
  const originalFetch = (globalThis as any).fetch;
  const request = {
    model: FREE,
    input: [{ role: "user", content: [{ type: "input_text", text: "hi" }] }],
    stream: true,
    tools: [responsesClientTool("read"), responsesClientTool("shell")],
  };
  try {
    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode('data: {"type":"response.created"'));
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const stalled = new OpencodeHeadersTransformer();
    (stalled as any).firstEventTimeoutMs = 25;
    await assert.rejects(
      () => stalled.transformRequestIn(structuredClone(request), zenResponses, makeContext()),
      (error: any) => {
        assert.equal(error.statusCode, 504);
        assert.equal(isFallbackEligibleError(error), true);
        assert.match(error.message, /no complete response event/);
        return true;
      }
    );

    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode(
              'data: {"type":"response.created"}\n\n' +
              'data: {"type":"response.in_progress"}\n\n' +
              'data: {"type":"response.output_item.added","item":{"type":"reasoning"}}\n\n'
            ));
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    // An open reasoning item is bounded by the reasoning timeout, not the
    // (shorter) output-progress timeout.
    const reasoningStall = new OpencodeHeadersTransformer();
    (reasoningStall as any).firstProgressTimeoutMs = 25;
    (reasoningStall as any).reasoningIdleTimeoutMs = 60;
    const reasoningStarted = Date.now();
    await assert.rejects(
      () => reasoningStall.transformRequestIn(structuredClone(request), zenResponses, makeContext()),
      (error: any) => {
        assert.equal(error.statusCode, 504);
        assert.equal(isFallbackEligibleError(error), true);
        assert.match(error.message, /reasoning sent no event within 60ms/);
        return true;
      }
    );
    assert.ok(Date.now() - reasoningStarted >= 55, "reasoning bound must replace the progress bound");

    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode(
              'data: {"type":"response.created"}\n\n' +
              'data: {"type":"response.in_progress"}\n\n'
            ));
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const noProgress = new OpencodeHeadersTransformer();
    (noProgress as any).firstProgressTimeoutMs = 25;
    await assert.rejects(
      () => noProgress.transformRequestIn(structuredClone(request), zenResponses, makeContext()),
      (error: any) => {
        assert.equal(error.statusCode, 504);
        assert.equal(isFallbackEligibleError(error), true);
        assert.match(error.message, /no output progress within 25ms/);
        return true;
      }
    );

    const event =
      'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n' +
      'data: {"type":"response.completed","response":{"id":"resp_1"}}\n\n';
    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            const bytes = new TextEncoder().encode(event);
            controller.enqueue(bytes.slice(0, 19));
            controller.enqueue(bytes.slice(19));
            controller.close();
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const passed = await new OpencodeHeadersTransformer().transformRequestIn(
      structuredClone(request),
      zenResponses,
      makeContext()
    );
    assert.equal(await passed.config.__providerResponse.text(), event);

    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode(
              'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
            ));
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const idle = new OpencodeHeadersTransformer();
    (idle as any).streamIdleTimeoutMs = 25;
    const idleResult = await idle.transformRequestIn(
      structuredClone(request), zenResponses, makeContext()
    );
    await assert.rejects(
      () => idleResult.config.__providerResponse.text(),
      /Zen stream idle/
    );
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

async function chatDeltasPassZenGate() {
  const originalFetch = (globalThis as any).fetch;
  const request = {
    model: FREE,
    messages: [{ role: "user", content: "hi" }],
    stream: true,
    tools: [chatClientTool("read"), chatClientTool("shell")],
  };
  try {
    // Chat chunks carry no `type`; content deltas are output progress. The
    // stream stays open, so passing the gate proves no wait for [DONE].
    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode(
              'data: {"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n' +
              'data: {"id":"c","choices":[{"index":0,"delta":{"content":"tok"},"finish_reason":null}]}\n\n'
            ));
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const tf = new OpencodeHeadersTransformer();
    (tf as any).firstProgressTimeoutMs = 50;
    (tf as any).streamIdleTimeoutMs = 50;
    const result = await tf.transformRequestIn(structuredClone(request), zenChat, makeContext());
    const reader = result.config.__providerResponse.body.getReader();
    const first = new TextDecoder().decode((await reader.read()).value);
    assert.match(first, /"content":"tok"/);
    void reader.cancel().catch(() => {});

    // A role-only opening chunk is not progress.
    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode(
              'data: {"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
            ));
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const stalled = new OpencodeHeadersTransformer();
    (stalled as any).firstProgressTimeoutMs = 25;
    await assert.rejects(
      () => stalled.transformRequestIn(structuredClone(request), zenChat, makeContext()),
      /no output progress/
    );
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

async function silentReasoningOutlivesProgressBound() {
  const originalFetch = (globalThis as any).fetch;
  const request = {
    model: FREE,
    input: [{ role: "user", content: [{ type: "input_text", text: "hi" }] }],
    stream: true,
    tools: [responsesClientTool("read"), responsesClientTool("shell")],
  };
  try {
    // Reasoning without summary deltas stays silent longer than both the
    // progress and idle bounds, then output arrives: no 504 either side.
    (globalThis as any).fetch = async () =>
      new Response(
        new ReadableStream({
          async start(controller) {
            const enc = new TextEncoder();
            controller.enqueue(enc.encode(
              'data: {"type":"response.created"}\n\n' +
              'data: {"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}\n\n'
            ));
            await sleep(120);
            controller.enqueue(enc.encode(
              'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning"}}\n\n' +
              'data: {"type":"response.output_text.delta","delta":"hi"}\n\n' +
              'data: {"type":"response.output_item.added","output_index":1,"item":{"type":"reasoning"}}\n\n'
            ));
            await sleep(120);
            controller.enqueue(enc.encode(
              'data: {"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning"}}\n\n' +
              'data: {"type":"response.completed","response":{"id":"r"}}\n\n'
            ));
            controller.close();
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } }
      );
    const tf = new OpencodeHeadersTransformer();
    (tf as any).firstProgressTimeoutMs = 40;
    (tf as any).streamIdleTimeoutMs = 40;
    (tf as any).reasoningIdleTimeoutMs = 1_000;
    const result = await tf.transformRequestIn(structuredClone(request), zenResponses, makeContext());
    const text = await result.config.__providerResponse.text();
    assert.match(text, /response\.completed/);
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

async function explicitClientSessionSeparatesConversations() {
  // Anonymous-by-router clients that still send a session header must not
  // collapse onto one Zen session just because their first message matches.
  const sent = installFetch();
  const tf = new OpencodeHeadersTransformer();
  const body = () => ({
    model: FREE,
    input: [{ type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] }],
    stream: true,
    tools: [responsesClientTool("read"), responsesClientTool("shell")],
  });
  const ctxFor = (session: string) => ({
    req: {
      headers: { "x-session-id": session, "user-agent": "pi" },
      ip: "127.0.0.1",
      log: { warn() {}, info() {}, debug() {} },
      server: { configService: { getHttpsProxy: () => undefined } },
    },
  });
  await tf.transformRequestIn(body(), zenResponses, ctxFor("conv-a") as any);
  await tf.transformRequestIn(body(), zenResponses, ctxFor("conv-b") as any);
  await tf.transformRequestIn(body(), zenResponses, ctxFor("conv-a") as any);
  const sessions = sent.map((call) => call.headers["x-opencode-session"]);
  assert.notEqual(sessions[0], sessions[1]);
  assert.equal(sessions[0], sessions[2]);
}

async function returnedBodyIsTheWireBody() {
  const sent = installFetch();
  const result = await new OpencodeHeadersTransformer().transformRequestIn(
    {
      model: FREE,
      input: [{ type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] }],
      stream: true,
      prompt_cache_key: "ccr_foreignkey",
      tools: [responsesClientTool("read"), responsesClientTool("shell")],
    },
    zenResponses,
    makeContext()
  );
  assert.equal(result.body.prompt_cache_key, sent[0].body.prompt_cache_key);
  assert.equal(result.body.prompt_cache_key, sent[0].headers["x-opencode-session"]);
}

async function main() {
  const originalFetch = (globalThis as any).fetch;
  try {
    await injectsResponsesStubsWithClonedSchemas();
    await injectsChatShapedStubs();
    await capsFreeTierToolSchemaDepth();
    await capsSchemaCombinatorContainers();
    await depthRelaxationCannotNarrowCombinators();
    await depthRelaxationDoesNotLeaveDanglingRefs();
    await relaxedReferenceTargetsCannotNarrowValidation();
    await aliasesCursorMockReadFile();
    await aliasesDevinMockExec();
    await mockToolsSurviveResponsesPipeline();
    await replayKeepsClientToolNamesAndResults();
    await aliasesNativeShellVariants();
    await aliasesCodeOnlyHarnesses();
    await createsStubsWhenToolsAbsent();
    await injectsFreeTierEnvSystemFingerprint();
    await skipsNativeStubsAndPaidModels();
    await rewritesResponsesStubCalls();
    await rewritesChatStubCalls();
    await aliasesSurviveFreshResponseContext();
    await stampsDetailedSummaryOnlyWhenReasoning();
    await cacheKeyEqualsSessionHeader();
    await sessionAffinitySurvivesToolHistory();
    await leavesNullAliasesAndForeignToolsAlone();
    await preservesPrototypeNamedToolsAlongsideGateCalls();
    await restoresJsonForNonStreamingResponsesClient();
    await terminalCancelCannotBlockJsonResponse();
    await bufferedTerminalSurvivesDebugAndLatencyTaps();
    await restoresJsonForNonStreamingChatClient();
    await firstZenEventMustComplete();
    await chatDeltasPassZenGate();
    await silentReasoningOutlivesProgressBound();
    await explicitClientSessionSeparatesConversations();
    await returnedBodyIsTheWireBody();
    console.log("opencode-gate-stubs: PASS");
  } finally {
    (globalThis as any).fetch = originalFetch;
  }
}

main().then(() => { process.exitCode = 0; }).catch((error) => {
  console.error(error);
  process.exit(1);
});
