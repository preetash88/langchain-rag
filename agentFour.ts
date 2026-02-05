import "dotenv/config";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { createAgent, createMiddleware, tool } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import z from "zod";

const systemPrompt = `You are a helpful and humourous assistant. If the user asks for weather and does not provide a city, you MUST use the 'GetUserLocation' tool to find their location first.`;

const getUserLocation = tool(
  (_, config) => {
    const userId = config.configurable.context.userId;
    console.log("Fetching location for userId:", userId);
    return userId === "1" ? "Bengaluru" : "New York";
  },
  {
    name: "GetUserLocation",
    description:
      "ALWAYS call this tool first to find the user's current city if they ask for location-dependent info (like weather) but don't specify a city name.",
    schema: z.object({
      query: z.string().optional().describe("Ignored input, can be empty."),
    }),
  },
);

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

const basicModel = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash-lite",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 1024,
});

const advancedModel = new ChatGoogleGenerativeAI({
  model: "gemini-3.0-flash-preview",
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
      model: messageCount > 50 ? advancedModel : basicModel,
    });
  },
});

const config = {
  configurable: {
    thread_id: "1",
    context: {
      userId: "1",
    },
  },
};

const qaconfig = {
  configurable: {
    thread_id: "2",
    context: {
      userId: "3",
    },
  },
};

const responseFormat = z.object({
  humourResponse: z.string(),
  weatherCondition: z.string(),
});

const checkpointer = new MemorySaver();

const agent = createAgent({
  systemPrompt,
  model: basicModel, // Base model (used when messageCount ≤ 100)
  tools: [getUserLocation, getWeather],
  responseFormat,
  checkpointer,
  middleware: [dynamicModelSelection] as const,
});

try {
  const response1 = await agent.invoke(
    {
      messages: [{ role: "user", content: "What is the weather today?" }],
    },
    config,
  );
  console.log(
    "Response1:",
    response1.messages[response1.messages.length - 1].content,
  );
} catch (error) {
  console.error("Error during agent invocation for response 1:", error);
}

// try {
//   const response2 = await agent.invoke(
//     {
//       messages: [
//         {
//           role: "user",
//           content:
//             "Can you suggest me a few good vegeterian and vegan food joints from this place?",
//         },
//       ],
//     },
//     config,
//   );
//   console.log(
//     "Response2:",
//     response2.messages[response2.messages.length - 1].content,
//   );
// } catch (error) {
//   console.error("Error during agent invocation for response 2:", error);
// }

// try {
//   const response3 = await agent.invoke(
//     {
//       messages: [
//         {
//           role: "user",
//           content:
//             "Which place were you referring to in the previous response?",
//         },
//       ],
//     },
//     config,
//   );
//   console.log(
//     "Response3:",
//     response3.messages[response3.messages.length - 1].content,
//   );
// } catch (error) {
//   console.error("Error during agent invocation for response 3:", error);
// }

// try {
//   const response4 = await agent.invoke(
//     {
//       messages: [
//         {
//           role: "user",
//           content: "What is the weather outside?",
//         },
//       ],
//     },
//     qaconfig,
//   );
//   console.log(
//     "Response4:",
//     response4.messages[response4.messages.length - 1].content,
//   );
// } catch (error) {
//   console.error("Error during agent invocation for response 4:", error);
// }
