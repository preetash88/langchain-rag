import "dotenv/config";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { createAgent, createMiddleware, tool } from "langchain";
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

const getResult = tool(
  (input) => {
    return `Its sunny out in ${input.city}`;
  },
  {
    name: "GetResult",
    description: "Gives the weather details of a specified city.",
    schema: z.object({
      city: z.string().describe("The city to get the weather for"),
    }),
  },
);

const getTime = tool(
  (input) => {
    return `The current time in ${input.city} is 3:00 PM`;
  },
  {
    name: "GetTime",
    description: "Gives the current time of a specified city.",
    schema: z.object({
      city: z.string().describe("The city to get the current time for"),
    }),
  },
);

const agent = createAgent({
  model: "gemini-2.5-flash-lite", // Base model (used when messageCount ≤ 100)
  tools: [getResult, getTime],
  middleware: [dynamicModelSelection],
});

const response = await agent.invoke({
  messages: [{ role: "user", content: "What is the weather & time in New York?" }],
});

console.log("Response:", response);
// console.log(
//   "Response:",
//   response.messages[response.messages.length - 1].content,
// );
