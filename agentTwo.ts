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

const getWeather = tool(
  (input) => {
    return `Its sunny out in ${input.city}`;
  },
  {
    name: "GetWeather",
    description: "Gives the weather details of a specified city.",
    schema: z.object({
      city: z.string().describe("The city to get the weather for"),
    }),
  },
);

// const getTime = tool(
//   (input) => {
//     return `The current time in ${input.city} is 3:00 PM`;
//   },
//   {
//     name: "GetTime",
//     description: "Gives the current time of a specified city.",
//     schema: z.object({
//       city: z.string().describe("The city to get the current time for"),
//     }),
//   },
// );

const systemPrompt = `You are a helpful and humourous assistant. If the user asks for weather and does not provide a city, you MUST use the 'GetUserLocation' tool to find their location first.`;

const responseFormat = z.object({
  humourResponse: z
    .string()
    .describe("A humorous response to the user's query."),
  weatherCondition: z
    .string()
    .describe("The weather condition in the specified city."),
});

const config = {
  context: {
    userId: "1",
  },
};

const getUserLocation = tool(
  (_, config) => {
    const userId = config.context.userId;
    return userId === "1" ? "Bengaluru" : "New York";
  },
  {
    name: "GetUserLocation",
    description:
      "ALWAYS call this tool first to find the user's current city if they ask for location-dependent info (like weather) but don't specify a city name.",
    schema: z.object({
      // We add this dummy field so the model has something to 'send',
      // even though we don't use it.
      query: z.string().optional().describe("Ignored input, can be empty."),
    }),
  },
);

const agent = createAgent({
  systemPrompt,
  model: "gemini-2.5-flash-lite", // Base model (used when messageCount ≤ 100)
  tools: [getUserLocation, getWeather],
  middleware: [dynamicModelSelection],
  responseFormat
});

const response = await agent.invoke(
  {
    messages: [
      // {
      //   role: "system",
      //   content:
      //     "You are a helpful assistant. If the user asks for weather and does not provide a city, you MUST use the 'GetUserLocation' tool to find their location first.",
      // },
      { role: "user", content: "What is the weather today?" },
    ],
  },
  config,
);

// console.log("Response:", response);
console.log(
  "Response:",
  response.messages[response.messages.length - 1].content,
);
