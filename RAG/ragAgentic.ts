import "dotenv/config";
import {
  createAgent,
  createMiddleware,
  tool,
  dynamicSystemPromptMiddleware,
} from "langchain";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";
import z from "zod";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import {
  ChatGoogleGenerativeAI,
  GoogleGenerativeAIEmbeddings,
} from "@langchain/google-genai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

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

const pdfPaths = [
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nke-10k-2023.pdf",
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\Nike-Inc-2025_10K.pdf",
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nike-growth-story.pdf",
];

const allDocs = [];

for (const pdfpath of pdfPaths) {
  const loader = new PDFLoader(pdfpath);
  const docs = await loader.load();
  console.log(`Loaded ${docs.length} documents from ${pdfpath}`);
  allDocs.push(...docs);
}

const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
const splitDocs = await textSplitter.splitDocuments(allDocs);
console.log(splitDocs.length);
// console.log(splitDocs[0].pageContent);

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "text-embedding-004",
});

const vectorStore = new MemoryVectorStore(embeddings);
await vectorStore.addDocuments(splitDocs);

const retrieval = tool(
  async ({ query }) => {
    const relevantDocs = await vectorStore.similaritySearch(query, 3);
    const docContent = relevantDocs.map((doc) => doc.pageContent).join("\n\n");

    return `You are a helpful assistant that answers questions based on the following retrieved documents:\n\n${docContent}\n\nUse only the above documents to answer the question. If you don't know the answer, say you don't know.`;
  },
  {
    name: "retrieval",
    description: "Retrieve information from multiple pdf documents",
    schema: z.object({
      query: z
        .string()
        .describe("The query to retrieve relevant documents for"),
    }),
  },
);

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
  tools: [...mcpTools, retrieval],
  middleware: [dynamicModelSelection],
  // responseFormat is required by the createAgent types; use a permissive any here or replace with a proper ResponseFormat
  responseFormat: {} as any,
} as any);

const response = await agent.invoke({
  messages: [
    {
      role: "user",
      content: "Fetch me the Product Details with product id 18",
    },
  ],
});

console.log("Response:", response);
// console.log(
//   "Response:",
//   response.messages[response.messages.length - 1].content,
// );
