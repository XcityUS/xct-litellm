"use client";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import TwoFactorSettings from "./TwoFactorSettings";

export default function TwoFactorPage() {
  const { accessToken } = useAuthorized();
  return <TwoFactorSettings accessToken={accessToken} />;
}
