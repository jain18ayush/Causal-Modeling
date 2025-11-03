heck yeah—here’s a compact “everything you need” kit you can keep open while building your Prisma + Next.js (App Router) todo app. It pulls together the setup, common gotchas, and all the Qs you asked (with docs at the end).

# Quick Setup (from zero to running)

1. **Create app + install Prisma**

```bash
npx create-next-app@latest todo --ts
cd todo
npm i @prisma/client
npm i -D prisma
```

2. **Init Prisma**

```bash
npx prisma init --datasource-provider sqlite
```

Creates `.env` and `prisma/schema.prisma`.

3. **Define model**
   `prisma/schema.prisma`

```prisma
generator client { provider = "prisma-client-js" }
datasource db { provider = "sqlite"; url = env("DATABASE_URL") }

model Todo {
  id        Int      @id @default(autoincrement())
  task      String
  done      Boolean  @default(false)
  createdAt DateTime @default(now())
}
```

4. **Migrate & generate client**

```bash
npx prisma migrate dev -n init
# (re)generate any time schema changes
npx prisma generate
```

5. **Prisma client singleton**
   `/lib/prisma.ts`

```ts
import { PrismaClient } from "@prisma/client";

const globalForPrisma = globalThis as unknown as { prisma?: PrismaClient };

export const prisma =
  globalForPrisma.prisma ??
  new PrismaClient({ log: ["query", "error", "warn"] });

if (process.env.NODE_ENV !== "production") globalForPrisma.prisma = prisma;
```

6. **Page + actions (Server Components + Server Actions)**
   `/app/actions.ts`

```ts
"use server";
import { prisma } from "@/lib/prisma";
import { revalidatePath } from "next/cache";

export async function createTodo(formData: FormData) {
  const task = String(formData.get("task") || "").trim();
  if (!task) return;
  await prisma.todo.create({ data: { task } }); // {task} == {task: task}
  revalidatePath("/");
}

export async function toggleTodo(id: number, done: boolean) {
  const parsedId = Number(id);
  if (!Number.isInteger(parsedId)) throw new Error("Invalid id");
  await prisma.todo.update({ where: { id: parsedId }, data: { done: !!done } });
  revalidatePath("/");
}

export async function deleteTodo(id: number) {
  const parsedId = Number(id);
  if (!Number.isInteger(parsedId)) throw new Error("Invalid id");
  await prisma.todo.delete({ where: { id: parsedId } });
  revalidatePath("/");
}
```

`/app/page.tsx` (Server Component)

```tsx
import { prisma } from "@/lib/prisma";
import { createTodo } from "./actions";
import TodoItem from "@/components/TodoItem";

export default async function HomePage() {
  const todos = await prisma.todo.findMany({ orderBy: { createdAt: "desc" } });
  return (
    <main className="mx-auto max-w-lg p-6 space-y-6">
      <h1 className="text-2xl font-bold">Todos</h1>
      <form action={createTodo} className="flex gap-2">
        <input name="task" placeholder="New Todo" className="flex-1 rounded border px-3 py-2" />
        <button className="rounded bg-black px-4 py-2 text-white">Add</button>
      </form>
      <ul className="space-y-2">
        {todos.map((t) => <TodoItem key={t.id} todo={t} />)}
      </ul>
    </main>
  );
}
```

`/components/TodoItem.tsx` (Client Component)

```tsx
"use client";
import { useTransition } from "react";
import { toggleTodo, deleteTodo } from "@/app/actions";

export default function TodoItem({ todo }: { todo: { id: number; task: string; done: boolean } }) {
  const [isPending, start] = useTransition();
  return (
    <li className="flex items-center justify-between rounded border p-3">
      <label className="flex items-center gap-3">
        <input
          type="checkbox"
          checked={todo.done}
          onChange={(e) => start(() => toggleTodo(todo.id, e.currentTarget.checked))}
        />
        <span className={todo.done ? "line-through text-gray-500" : ""}>{todo.task}</span>
      </label>
      <button
        onClick={() => start(() => deleteTodo(todo.id))}
        disabled={isPending}
        className="rounded px-2 py-1 text-sm text-red-600 hover:bg-red-50"
      >
        Delete
      </button>
    </li>
  );
}
```

7. **Run it**

```bash
npm run dev
```

---

# Cheat Sheet: Server vs Client Components

**Server Component (default in `/app`)**

* No `"use client"` at top.
* Runs on server, can call DB directly (Prisma), use server env vars.
* Ships **zero** JS to browser for that component.
* Great for data fetching + static/non-interactive UI.

**Client Component**

* First line: `"use client"`.
* Runs in browser (after hydration).
* Can use hooks (useState/useEffect/useTransition), DOM/window/localStorage, event handlers.
* Use when you need interactivity.

**Import rules (mental model)**

* **Server** can import **Client** (safe, common).
* **Client** should **not** import **Server** (server-only code can’t run in browser). If you need server data in a client island, fetch it in a parent server comp and pass as props, or call a Server Action.

**Common Qs**

* *Do I need `useEffect` to refresh after a mutation?* No. Use **Server Actions** + `revalidatePath("/")`. Client-only `router.refresh()` is optional for manual refreshes.
* *Can I put Prisma code in a Client Component?* No—server only.

**Docs**

* Server vs Client: nextjs.org → App Router → Server & Client Components
* Server Actions: nextjs.org → Server Actions & Mutations

---

# Cheat Sheet: Path aliases & folders

**Alias `@/`**

* Set in `tsconfig.json`:

```json
{
  "compilerOptions": {
    "baseUrl": ".",
    "paths": { "@/*": ["./*"] }
  }
}
```

* `@/components/TodoItem` → `<project-root>/components/TodoItem.tsx`

**Where to put Prisma client file**

* `lib/prisma.ts` (at project root), not under `/app/lib`.

**Typical layout**

```
app/         # routes & server components
components/  # client components & shared UI
lib/         # prisma.ts, utilities
prisma/      # schema.prisma, migrations
```

---

# Cheat Sheet: Prisma calls & shapes

**Create**

```ts
await prisma.todo.create({ data: { task } });
// { task } === { task: task }  (object property shorthand)
```

**Read**

```ts
const todos = await prisma.todo.findMany({
  where: { done: false },
  orderBy: { createdAt: "desc" },
});
```

**Update (requires unique `where`)**

```ts
await prisma.todo.update({
  where: { id: 1 },
  data: { done: true },
});
```

**Delete (requires unique `where`)**

```ts
await prisma.todo.delete({ where: { id: 1 } });
```

**Why did I see `todo.todo` in my component?**
Because your function parameter was the **whole props object**. Use destructuring:

```tsx
export default function TodoItem({ todo }: { todo: Todo }) { ... }
```

---

# Cheat Sheet: Server Actions

**Define**

```ts
"use server";
export async function actionName(...args) { ... }
```

**Call from client comp**

```tsx
startTransition(() => actionName(arg1, arg2));
```

**Refresh data after mutation**

```ts
import { revalidatePath } from "next/cache";
revalidatePath("/"); // invalidates cache → next render fetches fresh data
```

**When to use `router.refresh()`?**
Only if you want a client-triggered refresh without a path-based invalidate. Often not needed when you already call `revalidatePath` inside a Server Action.

---

# Common Errors & Fast Fixes

**“@prisma/client did not initialize… run prisma generate”**

* Run `npx prisma generate`.
* Make sure you import from `@prisma/client`, not from a custom path like `@/generated/...`.
* Ensure `generator client` in schema has **no** custom `output`.

**`Module not found: Can't resolve '@/generated/prisma'`**

* Don’t import generated client from `src/…`. Use:

```ts
import { PrismaClient } from "@prisma/client";
```

**`DATABASE_URL` missing**

* Ensure `.env` has `DATABASE_URL="file:./dev.db"` (SQLite) and `.env` is in project root.

**SQLite: “database is locked”**

* Stop dev server while migrating / close DB viewers (VS Code SQLite extensions).
* Remove sidecar files (`dev.db-wal`, `dev.db-shm`) if lingering.

**SQLite: “Unable to open the database file”**

* Ensure the relative path matches project root; `.env` sits beside `prisma/`.

**`id` is `undefined` in actions**

* Ensure client calls: `toggleTodo(todo.id, checked)` (argument order correct).
* Guard & log in action:

```ts
const parsedId = Number(id);
if (!Number.isInteger(parsedId)) throw new Error("Invalid id");
```

---

# Resetting & Inspecting the DB

**Reset**

```bash
npx prisma migrate reset
# or (SQLite)
rm dev.db && npx prisma migrate dev
```

**Inspect**

```bash
npx prisma studio   # GUI at http://localhost:5555
npx prisma migrate status
sqlite3 dev.db      # raw SQL for SQLite
```

**Seed (optional)**

```json
// package.json
{ "prisma": { "seed": "ts-node prisma/seed.ts" } }
```

`prisma/seed.ts` creates fixtures with `prisma.todo.createMany(...)`.

---

# Handy references (official docs)

* **Prisma**

  * Getting started & Client API (`create`, `findMany`, `update`, `delete`)
    [https://www.prisma.io/docs/orm/reference/prisma-client-reference](https://www.prisma.io/docs/orm/reference/prisma-client-reference)
  * Environment variables & database connections
    [https://www.prisma.io/docs/orm/prisma-schema/overview/environment-variables](https://www.prisma.io/docs/orm/prisma-schema/overview/environment-variables)
    [https://www.prisma.io/docs/orm/prisma-client/setup-and-configuration/databases-connections](https://www.prisma.io/docs/orm/prisma-client/setup-and-configuration/databases-connections)
  * Next.js troubleshooting (singleton pattern / HMR)
    [https://www.prisma.io/docs/orm/more/help-and-troubleshooting/nextjs-help](https://www.prisma.io/docs/orm/more/help-and-troubleshooting/nextjs-help)
  * Prisma Studio
    [https://www.prisma.io/docs/orm/tools/prisma-studio](https://www.prisma.io/docs/orm/tools/prisma-studio)
  * Migrate reset
    [https://www.prisma.io/docs/orm/prisma-migrate/commands#migrate-reset](https://www.prisma.io/docs/orm/prisma-migrate/commands#migrate-reset)

* **Next.js (App Router)**

  * Server vs Client Components
    [https://nextjs.org/docs/app/building-your-application/rendering/composition-patterns](https://nextjs.org/docs/app/building-your-application/rendering/composition-patterns)
  * Server Actions & Mutations
    [https://nextjs.org/docs/app/building-your-application/data-fetching/server-actions-and-mutations](https://nextjs.org/docs/app/building-your-application/data-fetching/server-actions-and-mutations)
  * `revalidatePath`
    [https://nextjs.org/docs/app/api-reference/functions/revalidatePath](https://nextjs.org/docs/app/api-reference/functions/revalidatePath)
  * Absolute imports & module aliases
    [https://nextjs.org/docs/app/building-your-application/configuring/absolute-imports-and-module-aliases](https://nextjs.org/docs/app/building-your-application/configuring/absolute-imports-and-module-aliases)

* **JavaScript/TypeScript**

  * Object property shorthand
    [https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/Object_initializer#property_definitions](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/Object_initializer#property_definitions)

---

If you want, I can drop this into a Markdown file (`SETUP_GUIDE.md`) or add a small “Troubleshooting checklist” you can paste into your README.
