// SPDX-License-Identifier: AGPL-3.0-only

import { Fragment, type ReactNode } from "react";
import { say } from "./say";

const NAMES = /(\{\w+\})/;
const ONE_NAME = /^\{(\w+)\}$/;

/** A sentence in the reader's language with something of the page in it, a name in bold for example: each language
 *  puts it where its grammar wants it. A name in braces with nothing given stays as it is written. */
export function sayWith(
  text: string,
  nodes: Record<string, ReactNode>,
): ReactNode {
  return say(text)
    .split(NAMES)
    .map((part, at) => {
      const name = ONE_NAME.exec(part)?.[1];
      const shown =
        name !== undefined && Object.hasOwn(nodes, name) ? nodes[name] : part;
      // biome-ignore lint/suspicious/noArrayIndexKey: the parts of one fixed sentence never change place
      return <Fragment key={at}>{shown}</Fragment>;
    });
}
