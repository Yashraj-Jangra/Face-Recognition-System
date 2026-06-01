/**
 * AppNavigator.tsx — Bottom tab + stack navigation
 */
import React from 'react';
import { NavigationContainer } from '@react-navigation/native';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { createStackNavigator } from '@react-navigation/stack';
import { View, Text, StyleSheet } from 'react-native';
import { colors, radius } from '../theme';

import HomeScreen   from '../screens/HomeScreen';
import EnrollScreen from '../screens/EnrollScreen';
import VerifyScreen from '../screens/VerifyScreen';
import SyncScreen   from '../screens/SyncScreen';

const Tab   = createBottomTabNavigator();
const Stack = createStackNavigator();

function TabIcon({ name, focused }: { name: string; focused: boolean }) {
  const icons: Record<string, string> = {
    Home: '⌂', Enroll: '+', Verify: '◉', Sync: '↑',
  };
  return (
    <View style={[styles.tabIcon, focused && styles.tabIconActive]}>
      <Text style={[styles.tabIconText, focused && styles.tabIconTextActive]}>
        {icons[name] ?? '?'}
      </Text>
    </View>
  );
}

function TabLabel({ name, focused }: { name: string; focused: boolean }) {
  return (
    <Text style={[styles.tabLabel, focused && styles.tabLabelActive]}>
      {name}
    </Text>
  );
}

function MainTabs() {
  return (
    <Tab.Navigator
      screenOptions={{
        headerShown: false,
        tabBarStyle: styles.tabBar,
        tabBarShowLabel: true,
      }}
    >
      <Tab.Screen
        name="Home"
        component={HomeScreen}
        options={{
          tabBarIcon: ({ focused }) => <TabIcon name="Home" focused={focused} />,
          tabBarLabel: ({ focused }) => <TabLabel name="Home" focused={focused} />,
        }}
      />
      <Tab.Screen
        name="Enroll"
        component={EnrollScreen}
        options={{
          tabBarIcon: ({ focused }) => <TabIcon name="Enroll" focused={focused} />,
          tabBarLabel: ({ focused }) => <TabLabel name="Enroll" focused={focused} />,
        }}
      />
      <Tab.Screen
        name="Verify"
        component={VerifyScreen}
        options={{
          tabBarIcon: ({ focused }) => <TabIcon name="Verify" focused={focused} />,
          tabBarLabel: ({ focused }) => <TabLabel name="Verify" focused={focused} />,
        }}
      />
      <Tab.Screen
        name="Sync"
        component={SyncScreen}
        options={{
          tabBarIcon: ({ focused }) => <TabIcon name="Sync" focused={focused} />,
          tabBarLabel: ({ focused }) => <TabLabel name="Sync" focused={focused} />,
        }}
      />
    </Tab.Navigator>
  );
}

export default function AppNavigator() {
  return (
    <NavigationContainer>
      <Stack.Navigator screenOptions={{ headerShown: false }}>
        <Stack.Screen name="Main" component={MainTabs} />
      </Stack.Navigator>
    </NavigationContainer>
  );
}

const styles = StyleSheet.create({
  tabBar: {
    backgroundColor: colors.bgCard,
    borderTopWidth: 1,
    borderTopColor: colors.border,
    height: 64,
    paddingBottom: 8,
    paddingTop: 6,
  },
  tabIcon: {
    width: 32, height: 32,
    borderRadius: radius.full,
    alignItems: 'center',
    justifyContent: 'center',
  },
  tabIconActive: {
    backgroundColor: `${colors.primary}22`,
  },
  tabIconText: {
    fontSize: 18,
    color: colors.textMuted,
  },
  tabIconTextActive: {
    color: colors.primary,
  },
  tabLabel: {
    fontSize: 10,
    color: colors.textMuted,
    marginTop: 2,
  },
  tabLabelActive: {
    color: colors.primary,
    fontWeight: '600',
  },
});
