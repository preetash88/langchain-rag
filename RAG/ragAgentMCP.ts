import "dotenv/config";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { createAgent, createMiddleware, tool } from "langchain";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";
import z from "zod";

const basicModel = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash-lite",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 1024,
});

const advancedModel = new ChatGoogleGenerativeAI({
  model: "gemini-3-flash-preview",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 2048,
});

const dynamicModelSelection = createMiddleware({
  name: "DynamicModelSelection",
  wrapModelCall: (request, handler) => {
    const messageCount = request.messages.length;

    return handler({
      ...request,
      model: messageCount > 100 ? advancedModel : basicModel,
    });
  },
});

//MCP Tools connection
const client = new MultiServerMCPClient({
  eccomerce: {
    transport: "stdio",
    command: "node",
    args: [
        "F:\\Projects\\mcp-ecommerce-crud\\mcp-ecommerce-crud\\src\\mcp\\server.js",
        
    ],
  },
});

const mcpTools = await client.getTools();

const agent = createAgent({
  model: basicModel, // Base model (used when messageCount ≤ 100)
  tools: [...mcpTools],
  middleware: [dynamicModelSelection],
});

const response = await agent.invoke({
  messages: [
    { role: "user", content: "Fetch me the Product Details with product id 18" },
  ],
});

console.log("Response:", response);
// console.log(
//   "Response:",
//   response.messages[response.messages.length - 1].content,
// );
